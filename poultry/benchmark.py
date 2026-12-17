"""Compare one change at a time on real Big Broiler clips. Never launches a study run."""
import argparse
import gc
import platform
import time
from pathlib import Path

import torch

from .engine import fingerprints, train_epoch, write_json
from .jepa import Adaptation, SHA256, check_weights, deterministic
from .media import ROOT, recordings


def compare(reference, run):
    ref, new = reference["epochs"], run["epochs"]
    if len(ref) != len(new):
        raise ValueError("Incompatible comparisons")
    pairs = [(x, y) for a, b in zip(ref, new) for x, y in zip(a["steps"], b["steps"], strict=True)]
    if any(a["inputs_sha256"] != b["inputs_sha256"] for a, b in zip(ref, new)):
        raise ValueError("Input or mask mismatch")
    return dict(max_loss_delta=max(abs(a["loss"]-b["loss"]) for a, b in pairs),
                max_grad_norm_delta=max(abs(a["grad_norm"]-b["grad_norm"]) for a, b in pairs),
                max_update_norm_delta=max(abs(a["update_norm"]-b["update_norm"]) for a, b in pairs),
                all_update_samples_equal=all(a["update_sha256"] == b["update_sha256"] for a, b in pairs),
                same_final_state=reference["fingerprints"] == run["fingerprints"],
                seconds_saved=reference["elapsed_s"] - run["elapsed_s"])


def identical(result):
    return (result["all_update_samples_equal"] and result["same_final_state"]
            and not any(result[k] for k in ("max_loss_delta", "max_grad_norm_delta",
                                           "max_update_norm_delta")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--started-unix", type=float, help="Keep the original budget on a retry")
    parser.add_argument("--seed", type=int, default=234)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5, help="Updates per short epoch")
    parser.add_argument("--confirm", action="store_true", help="Compare a complete recording pass")
    args = parser.parse_args()
    if not (0 < args.minutes <= 30) or min(args.steps, args.batch) < 1:
        parser.error("Select positive steps and batch, up to 30 minutes.")
    args.out.mkdir(parents=True, exist_ok=False)
    check_weights()
    sources = recordings()
    start = time.perf_counter()
    budget_start = args.started_unix or time.time()
    deadline = start + args.minutes * 60 - max(0, time.time() - budget_start)
    if deadline <= start:
        raise TimeoutError("Benchmark budget already spent")
    deterministic(args.seed)
    report = dict(seed=args.seed, batch=args.batch, lr=5e-6, ema=0.998, sha256=SHA256,
                  python=platform.python_version(), torch=torch.__version__,
                  device=torch.cuda.get_device_name(), started_unix=budget_start,
                  runs={}, comparisons={})

    def log():
        report["elapsed_s"] = time.perf_counter() - start
        write_json(args.out / "benchmark.json", report)

    def measure(name, workers, n, epochs, save=False):
        print(f"{name}   workers={workers}   clips={n} x {epochs}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        deterministic(args.seed)
        model = Adaptation()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        history, last = [], None
        for epoch in range(epochs):
            stats, last = train_epoch(model, sources, args.seed + epoch, n, args.batch, workers,
                                      deadline, last)
            history.append(stats)
            print(f"  epoch {epoch+1}   {stats['epoch_s']:.3f} s   "
                  f"GPU {stats['gpu_s']:.3f} s   data wait {stats['exposed_wait_s']:.3f} s   "
                  f"peak {stats['peak_allocated_mib']:.0f} MiB", flush=True)
        result = dict(workers=workers, epochs=history, fingerprints=fingerprints(model),
                      elapsed_s=sum(e["epoch_s"] for e in history))
        if save:
            torch.save({"target_encoder": model.teacher.state_dict()},
                       args.out / (name + ".pt"))
        report["runs"][name] = result
        log()
        return result

    try:
        print("Warm-up on real data, discarded before timing", flush=True)
        warm = Adaptation()
        train_epoch(warm, sources, args.seed + 5000, 2 * args.batch, args.batch, 0, deadline)
        del warm
        n = args.steps * args.batch
        baseline = measure("serial", 0, n, 2, True)
        for name, workers in [("serial_repeat", 0), ("prefetch", 1), ("parallel", 4)]:
            run = measure(name, workers, n, 2, name == "parallel")
            result = compare(baseline, run)
            report["comparisons"][name] = result
            print(name, result, flush=True)
            log()
        candidates = [k for k in ("prefetch", "parallel")
                      if identical(report["comparisons"][k])]
        if candidates:
            best = min(candidates, key=lambda k: report["runs"][k]["elapsed_s"])
            report["fastest_candidate"] = best
            noise = abs(report["comparisons"]["serial_repeat"]["seconds_saved"])
            gain = report["comparisons"][best]["seconds_saved"]
            needed = (baseline["elapsed_s"] + report["runs"][best]["elapsed_s"])*len(sources)/(n*2)
            if (args.confirm and gain > noise and identical(report["comparisons"]["serial_repeat"])
                    and time.perf_counter() + 1.4 * needed + 30 < deadline):
                base = measure("pass_serial", 0, len(sources), 1)
                other = measure("pass_candidate", report["runs"][best]["workers"], len(sources), 1)
                report["comparisons"]["recording_pass"] = compare(base, other)
        report["status"] = "complete"
    except TimeoutError:
        report["status"] = "time limit"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        log()


if __name__ == "__main__":
    main()
