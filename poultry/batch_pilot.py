"""Time different physical batches against the same effective batch of eight."""
import gc
import time
from statistics import median

import numpy as np
import torch

from .adapt import save_atomic
from .engine import fingerprints, ordered_map, tensor_digest, timed_decode, train_epoch, write_json
from .jepa import Adaptation, deterministic, masks_for, normalize
from .media import balanced_pass, recordings
from .probes import check_deadline

SEED = 234
EFFECTIVE = 8
STEPS = 6


def prepare_batches():
    jobs = balanced_pass(recordings(), SEED, 0)[:EFFECTIVE * (STEPS+1)]
    pairs = masks_for(EFFECTIVE, STEPS+1, SEED)
    batches, seconds = [], []
    start = time.monotonic()
    stream = ordered_map(timed_decode, jobs, 4)
    try:
        for pair in pairs:
            items = [next(stream) for _ in range(EFFECTIVE)]
            seconds.extend(s for _, s in items)
            batch = normalize([sample for sample, _ in items])
            masks = [[m.cuda() for m in group] for group in pair]
            batches.append((batch, masks))
    finally:
        stream.close()
    torch.cuda.synchronize()
    return batches, dict(seconds=time.monotonic()-start, worker_seconds=sum(seconds),
                         n=len(jobs), bytes=sum(x.nbytes for x, _ in batches),
                         inputs_sha256=tensor_digest(
                             t for x, pair in batches for t in (x, *pair[0], *pair[1])))


def named_weights(model):
    return {f"{name}.{k}": v for name, state in model.state().items() for k, v in state.items()}


def max_weight_delta(model, reference):
    # Compute complete-tensor differences outside the timing interval.
    values = {}
    for name, weight in named_weights(model).items():
        group = name.split(".")[0]
        difference = (weight.cpu()-reference[name]).abs().max().item()
        values[group] = max(values.get(group, 0), difference)
    return values


def snapshot(model):
    return torch.stack([p.detach().view(-1)[0] for p in model.params])


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def memory_budget():
    free, total = torch.cuda.mem_get_info()
    # Leave at least 1 GiB free for the Windows desktop and other applications.
    cap = min(total * 0.84, free - 1024**3)
    if cap < 10*1024**3:
        raise RuntimeError("Insufficient free VRAM for the matched comparison")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    return cap/2**20


def timed_run(batches, micro, name, root, ref, deadline):
    clear()
    deterministic(SEED)
    warm = Adaptation()
    warm.step_tensor(*batches[0], micro)
    torch.cuda.synchronize()
    del warm
    clear()
    deterministic(SEED)
    model = Adaptation()
    weights = snapshot(model)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    history, vectors, epochs = [], [], []
    last = None
    for epoch in range(2):
        begin = time.monotonic()
        for idx in range(1 + epoch * (STEPS//2), 1 + (epoch+1)*(STEPS//2)):
            check_deadline(deadline)
            events[0].record()
            loss, grad = model.step_tensor(*batches[idx], micro)
            events[1].record()
            new = snapshot(model)
            delta = (new-weights).cpu().numpy()
            vectors.append(delta)
            weights = new
            history.append(dict(loss=float(loss), grad_norm=float(grad),
                                update_norm=float(np.linalg.norm(delta)),
                                gpu_s=events[0].elapsed_time(events[1])/1000))
        end = time.monotonic()
        epochs.append(dict(wall_s=end-begin, gap_s=begin-last if last else None))
        last = end
    elapsed = sum(e["wall_s"] for e in epochs)
    result = dict(micro=micro, accumulation=EFFECTIVE//micro, epochs=epochs, steps=history,
                  wall_s=elapsed, clips_s=EFFECTIVE*STEPS/elapsed,
                  gpu_s=sum(s["gpu_s"] for s in history),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  fingerprints=fingerprints(model))
    changes = np.stack(vectors)
    if ref is None:
        ref = (result, changes, {k: v.cpu() for k, v in named_weights(model).items()})
    else:
        baseline, original, full = ref
        result.update(max_loss_delta=max(abs(x["loss"]-y["loss"])
                                         for x, y in zip(history, baseline["steps"])),
                      max_grad_norm_delta=max(abs(x["grad_norm"]-y["grad_norm"])
                                              for x, y in zip(history, baseline["steps"])),
                      max_sample_update_delta=float(np.max(np.abs(changes-original))),
                      max_weight_delta=max_weight_delta(model, full),
                      state_equal=result["fingerprints"] == baseline["fingerprints"])
    if name != "batch_repeat":
        save_atomic(root / (name + ".pt"), {"target_encoder": model.teacher.state_dict()})
    print(name, f"{result['clips_s']:.2f} clips/s   {result['peak_mib']:.0f} MiB",
          "weight deltas", result.get("max_weight_delta"), flush=True)
    return result, ref


def compare_batches(root, deadline):
    dest = root / "physical.json"
    if dest.exists():
        raise FileExistsError(dest)
    deterministic(SEED)
    cap_mib = memory_budget()
    batches, preparation = prepare_batches()
    results = {}
    report = dict(effective=EFFECTIVE, updates=STEPS, warmup=1, cap_mib=cap_mib,
                  preparation=preparation, measurements=results)
    ref = None
    for name, micro in [("batch_2", 2), ("batch_4", 4), ("batch_repeat", 2), ("batch_8", 8)]:
        check_deadline(deadline)
        print(f"Timing {name} from the original release", flush=True)
        try:
            measurement, ref = timed_run(batches, micro, name, root, ref, deadline)
            results[name] = measurement
        except torch.OutOfMemoryError:
            if micro == 2:
                raise
            results[name] = dict(micro=micro, status="memory limit", cap_mib=cap_mib)
            print(name, "exceeded the memory budget", flush=True)
        write_json(dest, report)
    first, repeat = (results[k]["wall_s"] for k in ("batch_2", "batch_repeat"))
    report["reference_wall_s"] = median((first, repeat))
    report["noise_s"] = abs(first-repeat)
    write_json(dest, report)


def confirm_batches(root, deadline):
    """End-to-end throughput with four decoders. No change to the learning arm."""
    from .benchmark import compare
    dest = root / "throughput.json"
    if dest.exists():
        raise FileExistsError(dest)
    sources = recordings()
    jobs = balanced_pass(sources, SEED, 0)
    report = dict(seed=SEED, effective=EFFECTIVE, workers=4, cap_mib=memory_budget(),
                  runs={}, comparisons={})
    for name, micro in (("batch_pass2", 2), ("batch_pass4", 4), ("batch_pass2_repeat", 2)):
        check_deadline(deadline)
        print(f"One recording pass with physical batch {micro}", flush=True)
        clear()
        deterministic(SEED)
        warm = Adaptation()
        train_epoch(warm, sources, SEED+5000, EFFECTIVE, EFFECTIVE, 4, deadline,
                    verify=False, physical=micro)
        del warm
        clear()
        deterministic(SEED)
        model = Adaptation()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        epoch, _ = train_epoch(model, sources, SEED, len(jobs), EFFECTIVE, 4, deadline,
                               jobs=jobs, physical=micro)
        data = dict(micro=micro, epochs=[epoch], elapsed_s=epoch["epoch_s"],
                    fingerprints=fingerprints(model))
        report["runs"][name] = data
        if name != "batch_pass2":
            report["comparisons"][name] = compare(report["runs"]["batch_pass2"], data)
            data["max_weight_delta"] = max_weight_delta(model, full)
        else:
            full = {k: v.cpu() for k, v in named_weights(model).items()}
        if name != "batch_pass2_repeat":
            save_atomic(root / (name + ".pt"), {"target_encoder": model.teacher.state_dict()})
        del model
        print(name, "wall", epoch["epoch_s"], "gpu", epoch["gpu_s"],
              "wait", epoch["exposed_wait_s"], "peak", epoch["peak_allocated_mib"], flush=True)
        write_json(dest, report)
