"""Run a separately scheduled Big Broiler adaptation from the official checkpoint."""
import argparse
import time
from pathlib import Path

import torch

from .engine import train_epoch, write_json
from .jepa import Adaptation, SHA256, check_weights, deterministic, load_weights
from .media import balanced_pass, recordings


def save_atomic(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, default=234)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--workers", type=int, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--clips", type=int, help="Total random windows per epoch (legacy default 223)")
    group.add_argument("--clips-per-recording", type=int,
                       help="Balanced passes per epoch, with a new temporal bin per pass")
    p.add_argument("--distinct-times", type=int, choices=[1, 2, 4, 8, 16, 32, 64, 128],
                   help="Cap distinct time windows per source across epochs for the replay control")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify-steps", action="store_true",
                   help="Record input, mask and sampled update hashes for comparison to a pilot")
    args = p.parse_args()
    balanced = args.clips_per_recording is not None
    if not balanced and args.distinct_times is not None:
        p.error("--distinct-times requires --clips-per-recording")
    passes = args.clips_per_recording if balanced else 1
    distinct = args.distinct_times or 128
    count = 223 if args.clips is None else args.clips
    if (min(args.epochs, count, passes, args.batch, args.lr) <= 0 or args.workers < 0
            or not 0 < args.ema < 1):
        p.error("Invalid adaptation parameters")
    if balanced and args.epochs * passes > 128 and args.distinct_times is None:
        p.error("Choose --distinct-times explicitly for schedules that reuse time windows")
    check_weights()
    sources = recordings()
    deterministic(args.seed)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    latest = args.out / "latest.pt"
    config = dict(seed=args.seed, clips=count*passes, batch=args.batch, lr=args.lr,
                  ema=args.ema, base_sha256=SHA256)
    if balanced:
        config.update(passes_per_epoch=passes, distinct_times=distinct, sampler="balanced-v1")
    model = Adaptation(args.lr, args.ema)
    history = []
    if args.resume:
        data = load_weights(latest)
        if config != data["config"]:
            raise ValueError("Cannot resume with changed learning settings")
        model.student.load_state_dict(data["encoder"])
        model.teacher.load_state_dict(data["target_encoder"])
        model.predictor.load_state_dict(data["predictor"])
        model.opt.load_state_dict(data["optimizer"])
        history = data["history"]
        del data
        if len(history) % passes or len(history) > args.epochs * passes:
            raise ValueError("Checkpoint is beyond the requested epoch")
    last = None
    for epoch in range(len(history) // passes, args.epochs):
        for _ in range(passes):
            index = len(history)
            jobs = balanced_pass(sources, args.seed, index, distinct) if balanced else None
            torch.cuda.reset_peak_memory_stats()
            result, last = train_epoch(model, sources, args.seed+index, count, args.batch,
                                       args.workers, previous_end=last, verify=args.verify_steps,
                                       jobs=jobs)
            result.update(epoch=epoch+1, recording_pass=index+1)
            history.append(result)
        save_atomic(latest, {**model.state(), "optimizer": model.opt.state_dict(),
                             "config": config, "history": history})
        write_json(args.out / "training.json", dict(config=config, history=history))
        current = history[-passes:]
        loss = sum(s["loss"] * s["clip_count"] for r in current for s in r["steps"]) / config["clips"]
        seconds = sum(r["epoch_s"] for r in current)
        print(f"Epoch {epoch+1}   loss {loss:.5f}   train {seconds:.2f}s   "
              f"checkpoint {time.perf_counter()-last:.2f}s", flush=True)
    save_atomic(args.out / "adapted.pt", {"target_encoder": model.teacher.state_dict(),
                                          "config": config, "epochs": len(history)//passes})


if __name__ == "__main__":
    main()
