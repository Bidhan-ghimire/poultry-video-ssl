"""Bounded pilot. Launch phases explicitly. Never starts a full study."""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from .devscore import score
from .engine import write_json
from .jepa import SHA256, WEIGHTS, check_weights
from .probes import check_deadline


def release():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=["baseline", "batch", "confirm", "learn", "check"])
    p.add_argument("--minutes", type=int, default=60)
    p.add_argument("--names", nargs="+")
    args = p.parse_args()
    root = args.root
    if not 1 <= args.minutes <= 60:
        p.error("Pilot limit must be between 1 and 60 minutes")
    budget = root / "budget.json"
    if args.phase == "baseline":
        root.mkdir(exist_ok=False, parents=True)
        start = time.time()
        write_json(budget, dict(start=start, stop=start+args.minutes*60, original=SHA256,
                                gpu=torch.cuda.get_device_name(0), torch=torch.__version__))
    header = json.loads(budget.read_text(encoding="utf8"))
    deadline = time.monotonic()+header["stop"]-time.time()-20
    check_deadline(deadline)
    if header["original"] != SHA256:
        raise ValueError("Different pretrained checkpoint across pilot phases")
    if args.phase != "check":
        check_weights()
        check_deadline(deadline)
    print(f"Pilot {args.phase}, {deadline-time.monotonic():.0f}s remaining", flush=True)
    if args.phase == "baseline":
        score(WEIGHTS, root / "original.json", deadline)
    elif args.phase == "batch":
        from .batch_pilot import compare_batches
        compare_batches(root, deadline)
    elif args.phase == "confirm":
        from .batch_pilot import confirm_batches
        confirm_batches(root, deadline)
    elif args.phase == "learn":
        from .coverage import compare_coverage
        compare_coverage(root, deadline, args.names)
    elif args.phase == "check":
        if not args.names:
            p.error("Specify checkpoint names for --names")
        for name in args.names:
            if not name.replace("_", "").isalnum():
                p.error("Use the local checkpoint stem")
            dest = root / (name+".json")
            if dest.exists():
                raise FileExistsError(dest)
            check_deadline(deadline)
            score(root/(name+".pt"), dest, deadline)
            release()
    print(f"Finished {args.phase} after {time.time()-header['start']:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
