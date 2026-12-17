"""Paired label-efficiency curves. Never invoked by the timing benchmark."""
import argparse
import json
import time
from pathlib import Path
from statistics import mean, stdev

import torch

from .engine import tensor_digest, write_json
from .jepa import SHA256, WEIGHTS, check_weights, deterministic, load_weights
from .media import BUDGETS, ROOT, SITES, audit, manifest, split
from .probes import extract, fit, metrics


def key(site, seed, pct):
    return f"{site}-{seed}-{pct}"


def summarize(results, rows, seeds, budgets, margin_pp):
    """Pooled macro-F1 across out-of-fold predictions, one score per seed."""
    classes = sorted({r["class"] for r in rows})
    pooled, site_scores = {}, {}
    for budget in budgets:
        pooled[budget] = {}
        for arm in ("A", "B"):
            values = []
            for seed in seeds:
                ids, guesses = [], []
                for site in SITES:
                    run = results[arm][key(site, seed, budget)]
                    ids.extend(run["test_indices"])
                    guesses.extend(run["predictions"])
                if len(set(ids)) != len(ids):
                    raise ValueError("Repeated out-of-fold prediction")
                truth = [classes.index(rows[i]["class"]) for i in ids]
                values.append(metrics(truth, guesses, classes)["macro_f1"])
            pooled[budget][arm] = dict(by_seed=values, mean=mean(values),
                                       sd=stdev(values) if len(values)>1 else None)
        pooled[budget]["delta_pp"] = 100*(pooled[budget]["B"]["mean"]-pooled[budget]["A"]["mean"])
        for site in SITES:
            pairs = [(results["A"][key(site, s, budget)], results["B"][key(site, s, budget)])
                     for s in seeds]
            for a, b in pairs:
                if a["train_indices"] != b["train_indices"] or a["test_indices"] != b["test_indices"]:
                    raise ValueError("Mismatched clips")
            delta = [100*(b["macro_f1"]-a["macro_f1"]) for a, b in pairs]
            site_scores[f"{site}-{budget}"] = dict(
                n_train=pairs[0][0]["train"], n_test=pairs[0][0]["evaluation"],
                A=mean(a["macro_f1"] for a, _ in pairs), B=mean(b["macro_f1"] for _, b in pairs),
                delta_pp=mean(delta), paired_delta_pp=delta)
    target = pooled[100]["A"]["mean"] - margin_pp/100
    minimum = {arm: next((p for p in sorted(budgets) if pooled[p][arm]["mean"] >= target), None)
               for arm in ("A", "B")}
    savings = 100*(1-minimum["B"]/minimum["A"]) if minimum["B"] is not None else None
    return dict(pooled=pooled, site_scores=site_scores, target=target, minimum_budget=minimum,
                relative_label_reduction_pct=savings,
                primary_mean_site_delta_pp=mean(site_scores[s+"-10"]["delta_pp"] for s in SITES))


def main():
    start = time.time()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapted", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cohort", required=True, choices=["release", "unique"])
    p.add_argument("--margin-pp", required=True, type=float, help="Full-label reference gap, in points")
    p.add_argument("--head-epochs", type=int, required=True)
    p.add_argument("--pilot", action="store_true", help="Only the 10 and 100 percent budgets")
    p.add_argument("--grouped", action="store_true",
                   help="Keep independent training and share validation reads across heads")
    p.add_argument("--resume", action="store_true", help="Restore saved heads in a grouped run")
    args = p.parse_args()
    if args.resume and not args.grouped:
        p.error("Only grouped runs save individual head checkpoints")
    if not 0 <= args.margin_pp < 100 or args.head_epochs < 1:
        p.error("Check margin and head epochs")
    seeds = [234, 235, 236]
    budgets = (10, 100) if args.pilot else BUDGETS
    rows = manifest()
    unique, _ = audit(rows)
    indices = unique if args.cohort == "unique" else list(range(len(rows)))
    check_weights()
    checkpoint = load_weights(args.adapted)
    if checkpoint.get("config", {}).get("base_sha256") != SHA256 or not checkpoint.get("epochs"):
        raise ValueError("Expected an adapted study checkpoint. Timing checkpoints are excluded.")
    settings = dict(
        adaptation=checkpoint["config"], epochs=checkpoint["epochs"], seeds=seeds,
        budgets=list(budgets), cohort=args.cohort, head_epochs=args.head_epochs,
        margin_pp=args.margin_pp, grouped=args.grouped, batch=16, lr=0.001, weight_decay=0.01,
        adapted_sha256=tensor_digest(checkpoint["target_encoder"].values()))
    if args.resume:
        if settings != json.loads((args.out / "settings.json").read_text(encoding="utf8")):
            raise ValueError("Study settings differ from saved run")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "settings.json", settings)
        write_json(args.out / "timing.json", dict(start=start))
    del checkpoint
    results = {"A": {}, "B": {}}
    for arm, path in [("A", WEIGHTS), ("B", args.adapted)]:
        deterministic(seeds[0])
        features = extract(path, indices, rows, ROOT / "features")
        print(arm, Path(features.filename).stem, flush=True)
        torch.cuda.empty_cache()
        if args.grouped:
            from .grouped import evaluate
            results[arm] = evaluate(arm, features, indices, rows, seeds, budgets,
                                    args.head_epochs, args.out)
            del features
            continue
        for site in SITES:
            for seed in seeds:
                for pct in budgets:
                    train, test = split(rows, indices, site, seed, pct)
                    record = fit(features, indices, rows, train, test, seed,
                                 epochs=args.head_epochs, keep_predictions=True)
                    name = key(site, seed, pct)
                    print(arm, name, record["macro_f1"], flush=True)
                    write_json(args.out / f"{arm}-{name}.json", record)
                    results[arm][name] = record
        del features
    summary = summarize(results, rows, seeds, budgets, args.margin_pp)
    write_json(args.out / "summary.json", summary)
    timing = json.loads((args.out / "timing.json").read_text(encoding="utf8"))
    timing["end"] = time.time()
    timing["wall_s"] = timing["end"]-timing["start"]
    write_json(args.out / "timing.json", timing)
    print(json.dumps(summary["pooled"], indent=2))


if __name__ == "__main__":
    main()
