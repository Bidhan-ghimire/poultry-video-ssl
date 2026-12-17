"""Fixed-view frozen features, paired attentive probes and site-aware metrics."""

import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .engine import ordered_map, tensor_digest, write_json
from .jepa import deterministic, frozen, normalize, probe
from .media import DATA, chicken_clip


def metrics(truth, predicted, labels):
    k = len(labels)
    confusion = np.zeros((k, k), dtype=np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    support, guesses, correct = confusion.sum(1), confusion.sum(0), confusion.diagonal()
    present = support > 0
    f1 = 2 * correct / np.maximum(support + guesses, 1)
    return dict(macro_f1=float(f1[present].mean()),
                accuracy=float(correct.sum() / support.sum()),
                recall={label: float(correct[i] / support[i]) if present[i] else None
                        for i, label in enumerate(labels)},
                false_positives=dict(zip(labels, (guesses - correct).tolist())),
                classes=labels, confusion=confusion.tolist())


def check_deadline(limit):
    if time.monotonic() >= limit:
        raise TimeoutError("Benchmark deadline reached")


def extract(path, indices, rows, directory, batch=4, workers=4, deadline=float("inf")):
    """Cache token features in bfloat16 without labels, per encoder and clip list."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate feature index")
    encoder = frozen(path)
    key = tensor_digest(encoder.state_dict().values())
    names = [rows[i]["clip"] for i in indices]
    names_sha = hashlib.sha256(chr(10).join(names).encode()).hexdigest()
    name = key[:16] + "-" + names_sha[:16]
    cache = directory / (name + ".npy")
    done = directory / (name + ".json")
    shape = (len(indices), 1568, 1024)
    if done.exists() and cache.exists():
        info = json.loads(done.read_text(encoding="utf8"))
        stored = np.load(cache, mmap_mode="r+")
        if (info["target_encoder"] != key or info["clips"] != names
                or stored.shape != shape or stored.dtype != np.uint16):
            raise ValueError("Invalid cache metadata")
        return stored
    store = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint16, shape=shape)
    start = time.monotonic()
    with zipfile.ZipFile(DATA / "ChickenAct" / "ChickenAct.zip") as z, torch.no_grad():
        def read(clip):
            try:
                return chicken_clip(z.read(clip))
            except Exception as e:
                raise ValueError(f"Decode failed: {clip}") from e
        clips = ordered_map(read, names, workers)
        try:
            for offset in range(0, len(names), batch):
                check_deadline(deadline)
                n = min(batch, len(names) - offset)
                data = normalize([next(clips) for _ in range(n)])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = encoder(data)
                if not torch.isfinite(x).all():
                    raise FloatingPointError("Invalid encoder features")
                store[offset:offset+n] = x.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                if offset % 256 == 0:
                    print(f"  {offset+n}/{len(names)}  {time.monotonic()-start:.1f} s", flush=True)
        finally:
            clips.close()
    store.flush()
    write_json(done, dict(target_encoder=key, clips=names, seconds=time.monotonic()-start))
    return store


def train_head(tokens_for, y, nclasses, train, seed, epochs, batch, lr, deadline, profile=None):
    """One seeded attentive classifier. Keep training independent of test labels."""
    deterministic(seed)
    model = probe(nclasses)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    rng = np.random.default_rng(seed)
    training = []
    last = None
    if profile is not None:
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        torch.cuda.reset_peak_memory_stats()
        initial = tensor_digest(model.state_dict().values())
    for epoch in range(epochs):
        started = time.perf_counter()
        gpu_s, input_s, gap_s = 0., 0., None
        model.train()
        order = rng.permutation(train)
        loss_sum = 0
        for start in range(0, len(train), batch):
            check_deadline(deadline)
            ids = order[start:start+batch]
            opt.zero_grad(set_to_none=True)
            if profile is not None:
                request = time.perf_counter()
            tokens = tokens_for(ids)
            if profile is not None:
                ready = time.perf_counter()
                input_s += ready-request
                if start == 0 and last is not None:
                    gap_s = ready-last
                begin.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(tokens).float()
            loss = F.cross_entropy(output, torch.from_numpy(y[ids]).cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite classification loss")
            loss.backward()
            opt.step()
            if profile is not None:
                end.record()
                end.synchronize()
                gpu_s += begin.elapsed_time(end)/1000
            loss_sum += len(ids) * loss.item()
            del tokens
        training.append(loss_sum / len(train))
        if profile is not None:
            last = time.perf_counter()
            profile.append(dict(epoch_s=last-started, gpu_s=gpu_s, exposed_wait_s=input_s,
                                gap_s=gap_s, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                initial_head_sha256=initial,
                                order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()))
    return model.eval(), training


def fit(cache, indices, rows, train, test, seed, epochs=3, batch=16, lr=0.001,
        deadline=float("inf"), keep_predictions=False):
    if set(train) & set(test) or not train or not test:
        raise ValueError("Empty or overlapping split")
    train_sites = {rows[i]["test_site_group"] for i in train}
    if train_sites & {rows[i]["test_site_group"] for i in test}:
        raise ValueError("Sites overlap")
    labels = sorted({row["class"] for row in rows})
    lookup = {idx: i for i, idx in enumerate(indices)}
    y = np.array([labels.index(r["class"]) for r in rows], dtype=np.int64)

    def tokens_for(items):
        stored = np.asarray(cache[[lookup[int(i)] for i in items]])
        return torch.from_numpy(stored).view(torch.bfloat16).cuda()

    model, training = train_head(tokens_for, y, len(labels), train, seed, epochs, batch, lr,
                                 deadline)
    predicted = []
    with torch.no_grad():
        for start in range(0, len(test), batch):
            check_deadline(deadline)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tokens_for(test[start:start+batch])).float()
            predicted.extend(logits.argmax(dim=-1).tolist())
    result = metrics(y[test], predicted, labels)
    result.update(train=len(train), evaluation=len(test), epochs=epochs, seed=seed,
                  lr=lr, batch=batch, training_loss=training,
                  head_sha256=tensor_digest(model.state_dict().values()),
                  predictions_sha256=hashlib.sha256(np.array(predicted, dtype="<i8").tobytes()).hexdigest())
    if keep_predictions:
        result.update(test_indices=test, predictions=predicted, train_indices=train)
    return result
