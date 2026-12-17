"""Run a separately scheduled Big Broiler adaptation from the official checkpoint."""
import argparse
import time
from pathlib import Path

import torch

from .engine import train_epoch, write_json
from .jepa import Adaptation, SHA256, check_weights, deterministic, load_weights
from .media import recordings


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
    p.add_argument("--clips", type=int, default=223, help="One window per recording by default")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.clips, args.batch, args.lr) <= 0 or not 0 < args.ema < 1:
        p.error("Invalid adaptation parameters")
    check_weights()
    sources = recordings()
    deterministic(args.seed)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    latest = args.out / "latest.pt"
    config = dict(seed=args.seed, clips=args.clips, batch=args.batch, lr=args.lr,
                  ema=args.ema, base_sha256=SHA256)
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
        if len(history) > args.epochs:
            raise ValueError("Checkpoint is beyond the requested epoch")
    last = None
    for epoch in range(len(history), args.epochs):
        torch.cuda.reset_peak_memory_stats()
        result, last = train_epoch(model, sources, args.seed+epoch, args.clips, args.batch,
                                   args.workers, previous_end=last, verify=False)
        history.append(result)
        save_atomic(latest, {**model.state(), "optimizer": model.opt.state_dict(),
                             "config": config, "history": history})
        write_json(args.out / "training.json", dict(config=config, history=history))
        loss = sum(s["loss"] * s["clip_count"] for s in result["steps"]) / result["clips"]
        print(f"Epoch {epoch+1}   loss {loss:.5f}   train {result['epoch_s']:.2f}s   "
              f"checkpoint {time.perf_counter()-last:.2f}s", flush=True)
    save_atomic(args.out / "adapted.pt", {"target_encoder": model.teacher.state_dict(),
                                          "config": config, "epochs": len(history)})


if __name__ == "__main__":
    main()
