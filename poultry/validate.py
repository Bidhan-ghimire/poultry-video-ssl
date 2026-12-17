"""Numerical-equivalence check on a development split, separate from the study."""
import argparse
import json
import time
from pathlib import Path

import torch

from .benchmark import identical
from .engine import write_json
from .jepa import deterministic
from .media import audit, manifest, split
from .probes import extract, fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--minutes", type=float, default=30, help="Total budget including SSL timing")
    p.add_argument("--feature-batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    root = args.directory
    info = json.loads((root / "benchmark.json").read_text(encoding="utf8"))
    remaining = min(args.minutes, 30) * 60 - (time.time() - info["started_unix"]) - 15
    if remaining <= 0:
        raise TimeoutError("No benchmark time remaining")
    deadline = time.monotonic() + remaining
    if info.get("status") != "complete":
        raise RuntimeError("Complete the SSL comparison before the validation check.")
    if not all(identical(info["comparisons"][key]) for key in ("serial_repeat", "parallel")):
        raise RuntimeError("State diverged. Inspect measured differences before assuming equivalence.")
    rows = manifest()
    keep, _ = audit(rows)
    seed = info["seed"]
    # JARTU stays untouched. F02 is an internal validation site, never a tuning set.
    train, dev = split(rows, keep, "F02", seed, 10, omit=("JARTU",))
    indices = train + dev
    print(f"Development only: {len(train)} labeled F03/F04 train, {len(dev)} F02 validation",
          flush=True)
    results = dict(train_sites=["F03", "F04"], validation_site="F02", sealed="JARTU",
                   budget_percent=10, source="short timing runs", epochs=3, checks={})
    for setting in ("serial", "parallel"):
        deterministic(seed)
        cache = extract(root / (setting + ".pt"), indices, rows, root / "features",
                        args.feature_batch, args.workers, deadline)
        # The second arm may reuse only an identical target encoder with the same clip list.
        if not Path(cache.filename).stem.startswith(info["runs"][setting]["fingerprints"]["target_encoder"][:16]):
            raise ValueError("Teacher fingerprint differs from the measured run")
        torch.cuda.empty_cache()
        result = fit(cache, indices, rows, train, dev, seed, epochs=3, deadline=deadline)
        print(setting, "macro-F1", result["macro_f1"], flush=True)
        results["checks"][setting] = result
        write_json(root / "validation.json", results)
        del cache
    a, b = results["checks"].values()
    results.update(absolute_gap_pp=100*abs(a["macro_f1"]-b["macro_f1"]),
                   within_tolerance=abs(a["macro_f1"]-b["macro_f1"]) <= 0.01,
                   same_predictions=a["predictions_sha256"] == b["predictions_sha256"],
                   elapsed_including_ssl_s=time.time()-info["started_unix"])
    write_json(root / "validation.json", results)
    print(f"Absolute gap {results['absolute_gap_pp']:.5f} points", flush=True)


if __name__ == "__main__":
    main()
