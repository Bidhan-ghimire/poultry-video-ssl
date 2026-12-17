"""Continue from a shared first pass. Vary only temporal starts at matched duration."""
import gc
import hashlib
import json
import time
from collections import defaultdict

import torch

from .adapt import save_atomic
from .devscore import score
from .engine import train_epoch, write_json
from .jepa import Adaptation, SHA256, deterministic, load_weights, masks_for
from .media import balanced_pass, recordings
from .probes import check_deadline

SEED = 234
BATCH = 2
WORKERS = 4
POLICY = {"cover": 128, "repeat": 1}
MILESTONES = (1, 2, 4, 8, 16, 32, 64, 128)


def timeline(sources, passes, distinct, seed=SEED):
    windows = defaultdict(list)
    for epoch in range(passes):
        for w in balanced_pass(sources, seed, epoch, distinct):
            windows[w.source.name].append(w.seconds)
    clipped = []
    for times in windows.values():
        times = sorted(set(times))
        if any(b-a < 4.0 for a, b in zip(times, times[1:])):
            raise ValueError("Overlapping planned clip spans")
        clipped.append(len(times))
    if not clipped or min(clipped) != max(clipped):
        raise ValueError("Unbalanced coverage")
    unique = sum(clipped)
    return dict(recordings=len(sources), passes=passes, exposures=passes*len(sources),
                unique_times_per_recording=clipped[0], distinct_windows=unique,
                nominal_span_seconds=2.4*unique,
                span_pct=100*2.4*unique/(len(sources)*600),
                sampled_frames=16*unique)


def controls(jobs, epoch):
    """Describe the nuisance variables shared by both conditions, excluding time."""
    spatial = [(w.source.name, w.x, w.y, w.size, w.flip) for w in jobs]
    h = hashlib.sha256(json.dumps(spatial).encode())
    pairs = masks_for(BATCH, len(jobs)//BATCH, SEED+epoch)
    if len(jobs) % BATCH:
        pairs += masks_for(len(jobs) % BATCH, 1, SEED+epoch+100000)
    for visible, hidden in pairs:
        for mask in visible+hidden:
            h.update(mask.numpy())
    return h.hexdigest()


def predecessor(root, policy, target):
    """Find the latest same-policy state, or the common first pass for a fork."""
    for count in reversed(MILESTONES):
        if count >= target:
            continue
        name = ("cover" if count == 1 else policy) + f"_{count}"
        path = root / (name + ".pt")
        if path.exists():
            return path
    return None


def milestone(root, policy, target, deadline):
    if policy not in POLICY or target not in MILESTONES or (policy == "repeat" and target == 1):
        raise ValueError("Use cover_1, then cover_N or repeat_N for power-of-two N")
    deterministic(SEED)
    sources = recordings()
    name = f"{policy}_{target}"
    dest = root / (name + ".pt")
    log = root / (name + "_training.json")
    parent = predecessor(root, policy, target)
    if dest.exists():
        raise FileExistsError(dest)
    if target > 1 and not parent:
        raise ValueError("Run cover_1 once before branching")
    model = Adaptation()
    history = []
    if parent:
        ckpt = load_weights(parent)
        if ckpt["base"] != SHA256 or ckpt["seed"] != SEED or ckpt["batch"] != BATCH:
            raise ValueError("Incompatible pilot checkpoint")
        model.student.load_state_dict(ckpt["encoder"])
        model.teacher.load_state_dict(ckpt["target_encoder"])
        model.predictor.load_state_dict(ckpt["predictor"])
        model.opt.load_state_dict(ckpt["optimizer"])
        history = ckpt["history"]
        del ckpt
    start_epoch = len(history)
    info = dict(name=name, base=SHA256, seed=SEED, batch=BATCH, workers=WORKERS,
                parent=parent.stem if parent else None, history=history,
                coverage=timeline(sources, target, POLICY[policy]))
    counterpart = root / (f"cover_{target}_training.json")
    check = None
    if policy == "repeat" and counterpart.exists():
        check = json.loads(counterpart.read_text(encoding="utf8"))["history"]
    last = None
    for epoch in range(start_epoch, target):
        check_deadline(deadline)
        jobs = balanced_pass(sources, SEED, epoch, POLICY[policy])
        sha = controls(jobs, epoch)
        if check and sha != check[epoch]["controls_sha256"]:
            raise ValueError("Crop, source order or mask mismatch")
        torch.cuda.reset_peak_memory_stats()
        stats, last = train_epoch(model, sources, SEED+epoch, len(jobs), BATCH, WORKERS,
                                  deadline, last, verify=True, jobs=jobs)
        stats["controls_sha256"] = sha
        stats["starts_s"] = {w.source.name: w.seconds for w in jobs}
        stats["mean_loss"] = sum(s["loss"]*s["clip_count"] for s in stats["steps"])/len(jobs)
        history.append(stats)
        write_json(log, info)
        print(f"{name}   pass {epoch+1}/{target}   {stats['epoch_s']:.1f}s   "
              f"L1 {stats['mean_loss']:.6f}   peak {stats['peak_allocated_mib']:.0f} MiB",
              flush=True)
    check_deadline(deadline)
    saved = time.monotonic()
    save_atomic(dest, {**model.state(), "optimizer": model.opt.state_dict(), **info})
    info["checkpoint_s"] = time.monotonic()-saved
    write_json(log, info)


def compare_coverage(root, deadline, names):
    for name in names or ["cover_1", "cover_4", "repeat_4", "cover_8", "repeat_8"]:
        policy, count = name.split("_")
        count = int(count)
        if policy not in POLICY or count not in MILESTONES:
            raise ValueError(name)
        checkpoint = root / (name + ".pt")
        results = root / (name + ".json")
        if results.exists():
            raise FileExistsError(results)
        check_deadline(deadline)
        print(f"{name}   {deadline-time.monotonic():.0f}s remaining", flush=True)
        if not checkpoint.exists():
            milestone(root, policy, count, deadline)
        gc.collect()
        torch.cuda.empty_cache()
        score(checkpoint, results, deadline)
        gc.collect()
        torch.cuda.empty_cache()
