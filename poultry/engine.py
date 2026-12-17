"""Single-GPU training with a bounded, ordered decode queue."""

import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .media import decode, schedule
from .jepa import masks_for, normalize


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def ordered_map(fn, items, workers):
    if not workers:
        yield from map(fn, items)
        return
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for _ in range(2 * workers):
            item = next(items, None)
            if item is None:
                break
            queue.append(pool.submit(fn, item))
        while queue:
            future = queue.popleft()
            item = next(items, None)
            if item is not None:
                queue.append(pool.submit(fn, item))
            yield future.result()


def timed_decode(window):
    start = time.perf_counter()
    clip = decode(window)
    return clip, time.perf_counter() - start


def tensor_digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def fingerprints(model):
    out = {k: tensor_digest(v.values()) for k, v in model.state().items()}
    for key in ("exp_avg", "exp_avg_sq"):
        out[key] = tensor_digest(model.opt.state[p][key] for p in model.params)
    return out


def train_epoch(model, sources, seed, count, batch, workers, deadline=float("inf"),
                previous_end=None, verify=True, jobs=None, physical=None):
    if batch < 1 or count < 1 or workers < 0:
        raise ValueError("Invalid epoch size, batch size or worker count")
    start = time.perf_counter()
    if jobs is None:
        jobs = schedule(sources, count, seed)
    if len(jobs) != count:
        raise ValueError("Window count and epoch length disagree")
    masks = masks_for(batch, count // batch, seed)
    if count % batch:
        masks += masks_for(count % batch, 1, seed + 100000)
    stream = ordered_map(timed_decode, jobs, workers)
    data_sha = hashlib.sha256()
    ticks = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    # One update vector across every trainable tensor, plus full end-of-run SHA-256s.
    def sample():
        return torch.stack([p.detach().reshape(-1)[0] for p in model.params])
    if verify:
        weights = sample()
    steps, first_ready = [], None
    try:
        for i, pair in enumerate(masks):
            if time.perf_counter() >= deadline:
                raise TimeoutError("Benchmark time limit reached")
            request = time.perf_counter()
            chunk = [next(stream) for _ in range(min(batch, count - i * batch))]
            clips = [c for c, _ in chunk]
            ready = time.perf_counter()
            first_ready = first_ready or ready
            if verify:
                for c in clips:
                    data_sha.update(c)
                for mask in pair[0] + pair[1]:
                    data_sha.update(mask.numpy())
            ticks[0].record()
            if physical is None:
                loss, norm = model.step(clips, pair)
            else:
                loss, norm = model.step_tensor(normalize(clips, model.device), pair, physical)
            ticks[1].record()
            if verify:
                new = sample()
                update = new - weights
                weights = new
            ticks[2].record()
            ticks[2].synchronize()
            step = dict(clip_count=len(clips), loss=loss.item(), grad_norm=norm.item(),
                        decode_cpu_s=sum(t for _, t in chunk), wait_s=ready-request,
                        gpu_s=ticks[0].elapsed_time(ticks[1]) / 1000,
                        hidden=[a.shape[1] for a in pair[1]])
            if not np.isfinite(step["loss"]):
                raise FloatingPointError("Non-finite V-JEPA loss")
            if verify:
                step["update_sha256"] = tensor_digest([update])
                step["update_norm"] = torch.linalg.vector_norm(update).item()
            steps.append(step)
            if (i+1) % 20 == 0:
                print(f"  step {i+1}/{len(masks)}   loss {step['loss']:.5f}", flush=True)
    finally:
        stream.close()
    end = time.perf_counter()
    result = dict(clips=count, steps=steps, epoch_s=end-start,
                  first_batch_wait_s=first_ready-start,
                  between_epochs_s=None if previous_end is None else first_ready-previous_end,
                  clips_per_s=count/(end-start), gpu_s=sum(s["gpu_s"] for s in steps),
                  exposed_wait_s=sum(s["wait_s"] for s in steps),
                  decode_worker_s=sum(s["decode_cpu_s"] for s in steps),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if verify:
        result["inputs_sha256"] = data_sha.hexdigest()
    return result, end
