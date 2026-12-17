"""Paired development probes on frozen encoders with one streamed validation pass."""
import hashlib
import time
from statistics import mean, stdev

import numpy as np
import torch

from .devdata import draws, inputs
from .engine import tensor_digest, write_json
from .jepa import deterministic, frozen, normalize
from .media import manifest
from .probes import check_deadline, metrics, train_head


def dev_split():
    rows = manifest()
    trains, union, dev = draws(rows)
    if any(rows[i]["test_site_group"] not in {"F03", "F04"} for i in union):
        raise ValueError("Invalid training site")
    if any(rows[i]["test_site_group"] != "F02" for i in dev) or set(union) & set(dev):
        raise ValueError("Invalid validation site")
    return rows, trains, union, dev


def score(path, result_path, deadline, seeds=None):
    """Re-encode every clip for each teacher. Reuse training tokens across probes."""
    start = time.monotonic()
    rows, trains, union, dev = dev_split()
    seeds = list(trains) if seeds is None else list(seeds)
    labels = sorted({r["class"] for r in rows})
    y = np.array([labels.index(r["class"]) for r in rows], dtype=np.int64)
    raw = inputs(rows, union+dev)
    positions = {idx: j for j, idx in enumerate(union+dev)}
    used = list(dict.fromkeys(i for seed in seeds for i in trains[seed]))
    lookup = {idx: i for i, idx in enumerate(used)}
    deterministic(234)
    torch.cuda.reset_peak_memory_stats()
    encoder = frozen(path)
    key = tensor_digest(encoder.state_dict().values())
    print(f"  teacher {key[:12]}   {len(used)} train + {len(dev)} validation clips", flush=True)

    @torch.no_grad()
    def encode(ids):
        out = []
        for offset in range(0, len(ids), 4):
            check_deadline(deadline)
            batch = normalize([raw[positions[i]] for i in ids[offset:offset+4]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = encoder(batch)
            out.append(features.to(torch.bfloat16))
        tokens = torch.cat(out)
        if not torch.isfinite(tokens).all():
            raise FloatingPointError("Non-finite teacher features")
        return tokens

    # Caching labels or changing the encoder between these passes is unnecessary.
    train_cache = torch.empty(len(used), 1568, 1024, device="cuda", dtype=torch.bfloat16)
    for offset in range(0, len(used), 16):
        block = used[offset:offset+16]
        train_cache[offset:offset+len(block)] = encode(block)
    torch.cuda.synchronize()
    encoded = time.monotonic()
    print(f"  encoded training clips in {encoded-start:.1f}s", flush=True)

    def tokens_for(ids):
        ids = torch.tensor([lookup[int(i)] for i in ids], device="cuda", dtype=torch.long)
        return train_cache.index_select(0, ids)

    heads, recorded, guesses = {}, {}, {}
    for seed in seeds:
        heads[seed], losses = train_head(tokens_for, y, len(labels), trains[seed], seed, 3,
                                        16, 0.001, deadline)
        recorded[seed] = dict(train=trains[seed], training_loss=losses,
                              head_sha256=tensor_digest(heads[seed].state_dict().values()))
        guesses[seed] = []
    del train_cache
    torch.cuda.empty_cache()
    trained = time.monotonic()
    with torch.no_grad():
        for offset in range(0, len(dev), 16):
            tokens = encode(dev[offset:offset+16])
            for seed, head in heads.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = head(tokens).float()
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Non-finite classification logits")
                guesses[seed].extend(logits.argmax(dim=-1).tolist())
            if (offset + 16) % 1024 == 0:
                print(f"  validated {offset+16}/{len(dev)}", flush=True)
    for seed, pred in guesses.items():
        recorded[seed].update(metrics(y[dev], pred, labels))
        recorded[seed].update(predictions=pred, predictions_sha256=hashlib.sha256(
            np.array(pred, dtype="<i8").tobytes()).hexdigest())
    scores = [recorded[s]["macro_f1"] for s in seeds]
    result = dict(teacher_sha256=key, paired=recorded, dev=dev, train_union=len(used),
                  mean_f1=mean(scores), sd_f1=stdev(scores) if len(scores)>1 else None,
                  train_features_s=encoded-start, head_training_s=trained-encoded,
                  validation_s=time.monotonic()-trained, seconds=time.monotonic()-start,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  classifier=dict(epochs=3, batch=16, lr=0.001, weight_decay=0.01))
    write_json(result_path, result)
    print(f"  {result_path.stem} F1 {scores}   mean {mean(scores):.5f}   "
          f"{result['seconds']:.1f}s", flush=True)
    return result
