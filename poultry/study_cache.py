"""Prepare both frozen feature caches and verify the original F02 pilot protocol."""
import argparse
import json
from pathlib import Path

import torch

from .devscore import dev_split
from .engine import write_json
from .jepa import WEIGHTS, check_weights, deterministic
from .media import ROOT, audit
from .pilot_report import differences
from .probes import extract, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    check_weights()
    verification = json.loads((args.root/"ssl/verification.json").read_text(encoding="utf8"))
    if not verification["matched"]:
        raise ValueError("Verify the full training run against the pilot first")
    rows, trains, _, dev = dev_split()
    indices, _ = audit(rows)
    for arm, path, previous in [("B", args.root/"ssl/adapted.pt", "cover_4"),
                                ("A", WEIGHTS, "original")]:
        deterministic(234)
        ref = json.loads((args.pilot/(previous+".json")).read_text(encoding="utf8"))
        if dev != ref["dev"] or any(ids != ref["paired"][str(s)]["train"] for s, ids in trains.items()):
            raise ValueError("Pilot and verification splits differ")
        print(f"Extracting {arm} frozen features for {len(indices)} distinct clips", flush=True)
        torch.cuda.reset_peak_memory_stats()
        cache = extract(path, indices, rows, ROOT/"features", workers=4)
        meta = json.loads(Path(cache.filename).with_suffix(".json").read_text(encoding="utf8"))
        if meta["target_encoder"] != ref["teacher_sha256"]:
            raise ValueError("Different teacher in the feature cache")
        peak = torch.cuda.max_memory_allocated()/2**20
        print(f"Checking {arm} on the original F02 development split", flush=True)
        results = {}
        for seed, train in trains.items():
            results[str(seed)] = fit(cache, indices, rows, train, dev, seed, epochs=3,
                                     batch=16, lr=0.001, keep_predictions=True)
        scores = {s: v["macro_f1"] for s, v in results.items()}
        reference = {s: v["macro_f1"] for s, v in ref["paired"].items()}
        delta = differences(scores, reference)
        equal = all(r["predictions_sha256"] == ref["paired"][s]["predictions_sha256"]
                    for s, r in results.items())
        check = dict(scores=scores, reference=reference, delta=delta, predictions_equal=equal,
                     teacher_sha256=meta["target_encoder"], feature_shape=list(cache.shape),
                     extraction_s=meta["seconds"], peak_allocated_mib=peak,
                     within_one_point=delta["max_abs_pp"] <= 1 + 1e-10)
        print(arm, check, flush=True)
        write_json(args.root/f"development_{arm}.json", dict(check=check, results=results))
        if not check["within_one_point"]:
            raise ValueError("Development macro-F1 exceeded the agreed tolerance")
        del cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
