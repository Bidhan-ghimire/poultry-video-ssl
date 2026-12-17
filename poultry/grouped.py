"""Fit the same independent probes, then stream each site's validation tokens once."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .adapt import save_atomic
from .engine import tensor_digest, write_json
from .jepa import load_weights, probe
from .media import SITES, split
from .probes import metrics, train_head

GIB = 1024**3


class FeatureRows:
    """Read whole feature rows into CPU memory without paging in a 49 GB mapping."""
    def __init__(self, data, workers=4):
        self.shape, self.dtype = data.shape, data.dtype
        self.itemsize, self.offset = data.itemsize, data.offset
        self.stride = data.strides[0]
        if self.stride != self.itemsize*int(np.prod(self.shape[1:])) or not data.flags.c_contiguous:
            raise ValueError("Expected contiguous cached rows")
        self.stack = ExitStack()
        try:
            self.files = [self.stack.enter_context(open(data.filename, "rb", buffering=0))
                          for _ in range(workers)]
            self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            ids = [len(data)-1, len(data)//2, 0]
            if not np.array_equal(self[ids], data[ids]):
                raise ValueError("Different bytes from the feature cache")
        except BaseException:
            self.stack.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()

    def __getitem__(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.shape[0]):
            raise IndexError("Invalid cache positions")
        buf = np.empty((len(ids), *self.shape[1:]), dtype=self.dtype)
        if not len(ids):
            return buf

        def fill(file, lo, hi):
            while lo < hi:
                end = lo+1
                while end < hi and ids[end] == ids[end-1]+1:
                    end += 1
                file.seek(self.offset+int(ids[lo])*self.stride)
                if file.readinto(buf[lo:end]) != (end-lo)*self.stride:
                    raise EOFError("Incomplete feature row")
                lo = end

        block = (len(ids)+len(self.files)-1)//len(self.files)
        jobs = [self.pool.submit(fill, f, start, min(start+block, len(ids)))
                for f, start in zip(self.files, range(0, len(ids), block))]
        for job in jobs:
            job.result()
        return buf


def read_tokens(data, positions, device):
    """Copy uint16 storage without changing the bfloat16 bit pattern."""
    return torch.from_numpy(data[positions]).view(torch.bfloat16).to(device)


class DrawCache:
    """Keep the most reused portion of one nested draw on GPU, then in host RAM."""
    def __init__(self, data, lookup, train, device="cuda", gpu_bytes=None, host_bytes=10*GIB):
        self.data, self.device = data, device
        self.location = {i: j for j, i in enumerate(train)}
        self.source = np.array([lookup[i] for i in train], dtype=np.int64)
        shape = data.shape[1:]
        row_bytes = int(np.prod(shape))*data.itemsize
        if gpu_bytes is None:
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            gpu_bytes = min(10*GIB, max(0, free-4*GIB))
        self.fast = min(len(train), gpu_bytes//row_bytes)
        self.resident = min(len(train), self.fast+host_bytes//row_bytes)
        self.gpu = torch.empty((self.fast, *shape), dtype=torch.bfloat16, device=device)
        self.host = np.empty((self.resident-self.fast, *shape), dtype=data.dtype)
        # Traverse the source file in ascending order, retaining each clip's original index.
        order = np.argsort(self.source[:self.resident])
        for start in range(0, len(order), 32):
            positions = order[start:start+32]
            hot = positions[positions < self.fast]
            warm = positions[positions >= self.fast]
            if len(hot):
                ix = torch.as_tensor(hot, device=device)
                self.gpu.index_copy_(0, ix, read_tokens(data, self.source[hot], device))
            if len(warm):
                self.host[warm-self.fast] = data[self.source[warm]]

    def __call__(self, ids):
        p = np.array([self.location[int(i)] for i in ids], dtype=np.int64)
        if np.all(p < self.fast):
            return self.gpu.index_select(0, torch.as_tensor(p, device=self.device))
        out = torch.empty((len(p), *self.data.shape[1:]), dtype=torch.bfloat16, device=self.device)
        for lo, hi, source in ((0, self.fast, "gpu"), (self.fast, self.resident, "host"),
                               (self.resident, len(self.source), "disk")):
            where = np.flatnonzero((p >= lo) & (p < hi))
            if not len(where):
                continue
            rows = p[where]
            if source == "gpu":
                block = self.gpu.index_select(0, torch.as_tensor(rows, device=self.device))
            elif source == "host":
                block = read_tokens(self.host, rows-self.fast, self.device)
            else:
                block = read_tokens(self.data, self.source[rows], self.device)
            out.index_copy_(0, torch.as_tensor(where, device=self.device), block)
        return out

    def check(self):
        # Test boundaries and mixed order with the file-backed inputs.
        positions = sorted({0, self.fast-1, self.fast, self.resident-1, self.resident,
                            len(self.source)-1}, reverse=True)
        positions = [p for p in positions if 0 <= p < len(self.source)]
        names = list(self.location)
        got = self([names[p] for p in positions])
        expected = read_tokens(self.data, self.source[positions], self.device)
        if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
            raise ValueError("Staged token bytes differ")


def load_head(path, meta, classes):
    saved = load_weights(path)
    if saved["meta"] != meta:
        raise ValueError(f"Incompatible cached classifier {path.name}")
    model = probe(classes)
    model.load_state_dict(saved["head"])
    if tensor_digest(model.state_dict().values()) != saved["record"]["head_sha256"]:
        raise ValueError("Classifier integrity check failed")
    return model.eval(), saved["record"]


def train_draw(features, lookup, y, classes, train, seed, requests, folder, teacher, epochs):
    models, records = {}, {}
    staged = None
    for name, count in requests:
        path = folder/(name+".pt")
        ids = train[:count]
        meta = dict(teacher=teacher, train=ids, seed=seed, epochs=epochs, batch=16, lr=0.001)
        if path.exists():
            model, record = load_head(path, meta, classes)
        else:
            if staged is None:
                started = time.perf_counter()
                staged = DrawCache(features, lookup, train)
                staged.check()
                stage_s = time.perf_counter()-started
                print(f"  {name}  staged {staged.fast} GPU + {staged.resident-staged.fast} host"
                      f" in {stage_s:.1f}s", flush=True)
            profile = []
            model, losses = train_head(staged, y, classes, ids, seed, epochs, 16, 0.001,
                                       float("inf"), profile=profile)
            record = dict(train=len(ids), epochs=epochs, seed=seed, lr=0.001, batch=16,
                          train_indices=ids, training_loss=losses, profile=profile,
                          head_sha256=tensor_digest(model.state_dict().values()),
                          teacher_sha256=teacher, stage_s=stage_s)
            stage_s = 0.
            save_atomic(path, dict(head=model.state_dict(), record=record, meta=meta))
            print(f"  fit {name}  {sum(p['epoch_s'] for p in profile):.1f}s"
                  f"  loss {losses[-1]:.5f}", flush=True)
        model.zero_grad(set_to_none=True)
        models[name] = model.requires_grad_(False)
        records[name] = record
    return models, records


@torch.no_grad()
def score_site(features, lookup, y, labels, test, models, records, out):
    predictions = {k: [] for k in models}
    if any(set(test).intersection(r["train_indices"]) for r in records.values()):
        raise ValueError("Training and validation overlap")
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for offset in range(0, len(test), 16):
        ids = [lookup[i] for i in test[offset:offset+16]]
        tokens = read_tokens(features, ids, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name, model in models.items():
                predictions[name].append(model(tokens).float())
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20
    for name, logits in predictions.items():
        scores = torch.cat(logits)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite validation logits")
        pred = scores.argmax(-1).tolist()
        record = records[name]
        record.update(metrics(y[test], pred, labels))
        record.update(test_indices=test, predictions=pred, evaluation=len(test),
                      site_validation_s=seconds, site_validation_peak_mib=peak,
                      predictions_sha256=tensor_digest([torch.tensor(pred, dtype=torch.int64)]))
        write_json(out/(name+".json"), record)
    print(f"  scored {len(models)} heads on {len(test)} clips in {seconds:.1f}s", flush=True)


def evaluate(arm, features, indices, rows, seeds, budgets, epochs, out):
    """Group evaluation only. All label budgets still train from independent initial heads."""
    metadata = json.loads(Path(features.filename).with_suffix(".json").read_text(encoding="utf8"))
    teacher = metadata["target_encoder"]
    with FeatureRows(features) as data:
        return evaluate_rows(arm, data, teacher, indices, rows, seeds, budgets, epochs, out)


def evaluate_rows(arm, features, teacher, indices, rows, seeds, budgets, epochs, out):
    labels = sorted({row["class"] for row in rows})
    y = np.array([labels.index(row["class"]) for row in rows], dtype=np.int64)
    lookup = {i: j for j, i in enumerate(indices)}
    folder = out/"heads"
    folder.mkdir(exist_ok=True)
    result = {}
    for site in SITES:
        heads, records = {}, {}
        for seed in seeds:
            train, test = split(rows, indices, site, seed, 100)
            if any(rows[i]["test_site_group"] == site for i in train):
                raise ValueError("Training contains held-out site")
            requests = [(f"{arm}-{site}-{seed}-{p}", round(len(train)*p/100)) for p in budgets]
            models, fits = train_draw(features, lookup, y, len(labels), train, seed, requests,
                                      folder, teacher, epochs)
            heads.update(models)
            records.update(fits)
            del models, fits
        torch.cuda.empty_cache()
        print(f"Scoring {arm} {site}", flush=True)
        score_site(features, lookup, y, labels, test, heads, records, out)
        result.update({k[2:]: v for k, v in records.items()})
        del heads
        torch.cuda.empty_cache()
    return result
