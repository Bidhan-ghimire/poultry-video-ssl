"""Recompute all scores, check paired fits, and summarize the full study on CPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
import torch

from .engine import tensor_digest, write_json
from .jepa import load_weights
from .media import BUDGETS, SITES, audit, manifest, split
from .probes import metrics
from .study import key, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_fit(record, rows, labels, train, test, seed, teacher, settings):
    if (record["train_indices"] != train or record["test_indices"] != test
            or set(train).intersection(test) or record["seed"] != seed
            or record["train"] != len(train) or record["evaluation"] != len(test)
            or record["teacher_sha256"] != teacher or record["lr"] != settings["lr"]
            or record["batch"] != settings["batch"] or record["epochs"] != settings["head_epochs"]):
        raise ValueError("Mismatched split, teacher or classifier settings")
    pred = np.array(record["predictions"], dtype="<i8")
    if (pred.shape != (len(test),) or pred.min() < 0 or pred.max() >= len(labels)
            or hashlib.sha256(pred.tobytes()).hexdigest() != record["predictions_sha256"]):
        raise ValueError("Invalid prediction sequence")
    truth = [labels.index(rows[i]["class"]) for i in test]
    result = metrics(truth, pred, labels)
    if any(record[k] != v for k, v in result.items()):
        raise ValueError("Metrics differ from predictions")
    if (len(record["profile"]) != record["epochs"] or len(record["training_loss"]) != record["epochs"]
            or not all(map(math.isfinite, record["training_loss"]))):
        raise ValueError("Invalid epoch history")
    rng = np.random.default_rng(seed)
    for epoch in record["profile"]:
        order = rng.permutation(train).astype("<i8")
        if epoch["order_sha256"] != hashlib.sha256(order.tobytes()).hexdigest():
            raise ValueError("Unexpected training order")


def paired_conditions(a, b):
    fields = ("initial_head_sha256", "order_sha256")
    return all(x[k] == y[k] for x, y in zip(a["profile"], b["profile"], strict=True)
               for k in fields)


def profile(records):
    epochs = [e for r in records for e in r["profile"]]
    gaps = [e["gap_s"] for e in epochs if e["gap_s"] is not None]
    return dict(heads=len(records), epochs=len(epochs),
                train_s=sum(e["epoch_s"] for e in epochs),
                gpu_s=sum(e["gpu_s"] for e in epochs),
                input_s=sum(e["exposed_wait_s"] for e in epochs),
                staging_s=sum(r["stage_s"] for r in records),
                median_gap_s=median(gaps) if gaps else None,
                peak_mib=max(e["peak_mib"] for e in epochs))


def export_tables(folder, results, seeds, budgets, labels, missing):
    """Export aggregate metrics only. Clip paths and predictions remain local."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"paired-scores.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["held_out", "label_pct", "seed", "train_n", "test_n",
                         "original_macro_f1", "adapted_macro_f1", "delta_pp", "absent_train_classes"])
        for site in SITES:
            for pct in budgets:
                for seed in seeds:
                    k = key(site, seed, pct)
                    a, b = results["A"][k], results["B"][k]
                    writer.writerow([site, pct, seed, a["train"], a["evaluation"],
                                     a["macro_f1"], b["macro_f1"], 100*(b["macro_f1"]-a["macro_f1"]),
                                     " ".join(missing[k])])
    with (folder/"class-recall.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["held_out", "label_pct", "class", "examples_per_draw",
                         "original_recall", "adapted_recall", "original_mean_false_positives",
                         "adapted_mean_false_positives"])
        for site in (*SITES, "pooled"):
            use = SITES if site == "pooled" else [site]
            for pct in budgets:
                counts = {arm: sum(np.asarray(table[key(s, seed, pct)]["confusion"])
                                   for s in use for seed in seeds) for arm, table in results.items()}
                for i, label in enumerate(labels):
                    support = counts["A"][i].sum()
                    recall = [m[i, i]/support if support else None for m in counts.values()]
                    fp = [(m[:, i].sum()-m[i, i])/len(seeds) for m in counts.values()]
                    writer.writerow([site, pct, label, support//len(seeds), *recall, *fp])


def verify(root, check_weights=False, tables=None):
    torch.set_num_threads(4)
    out = root/"paired"
    settings = read(out/"settings.json")
    seeds, budgets = settings["seeds"], settings["budgets"]
    if (settings["cohort"] != "unique" or tuple(budgets) != BUDGETS
            or seeds != [234, 235, 236] or not settings["grouped"]):
        raise ValueError("Expected the complete, paired study on the deduplicated cohort")
    rows = manifest()
    indices, audit_log = audit(rows)
    labels = sorted({r["class"] for r in rows})
    dev = {arm: read(root/f"development_{arm}.json")["check"] for arm in ("A", "B")}
    ssl = read(root/"ssl/verification.json")
    if (not ssl["matched"] or not all(d["within_one_point"] for d in dev.values())
            or ssl["teacher_sha256"] != dev["B"]["teacher_sha256"]
            or settings["adapted_sha256"] != ssl["teacher_sha256"]
            or dev["A"]["teacher_sha256"] == dev["B"]["teacher_sha256"]):
        raise ValueError("Teacher or development check failed")
    results = {"A": {}, "B": {}}
    missing = {}
    for site in SITES:
        for seed in seeds:
            for pct in budgets:
                name = key(site, seed, pct)
                train, test = split(rows, indices, site, seed, pct)
                missing[name] = sorted(set(labels)-{rows[i]["class"] for i in train})
                for arm in results:
                    fit = f"{arm}-{name}"
                    record = read(out/(fit+".json"))
                    check_fit(record, rows, labels, train, test, seed, dev[arm]["teacher_sha256"], settings)
                    if check_weights:
                        saved = load_weights(out/"heads"/(fit+".pt"))
                        if tensor_digest(saved["head"].values()) != record["head_sha256"]:
                            raise ValueError(f"Wrong weights for {fit}")
                        del saved
                    results[arm][name] = record
                if not paired_conditions(results["A"][name], results["B"][name]):
                    raise ValueError(f"Unpaired initialization or shuffle for {name}")
    summary = summarize(results, rows, seeds, budgets, settings["margin_pp"])
    if json.loads(json.dumps(summary)) != read(out/"summary.json"):
        raise ValueError("Study summary differs from recomputed aggregate")
    if tables:
        export_tables(tables, results, seeds, budgets, labels, missing)
    curves, recall = {}, {}
    for pct in budgets:
        paired = [100*(b-a) for a, b in zip(summary["pooled"][pct]["A"]["by_seed"],
                                           summary["pooled"][pct]["B"]["by_seed"], strict=True)]
        site_rows = [summary["site_scores"][f"{s}-{pct}"] for s in SITES]
        curves[pct] = dict(paired_pp=paired, paired_sd_pp=stdev(paired),
                           equal_site_mean_pp=mean(v["delta_pp"] for v in site_rows),
                           labels_per_fold={s: v["n_train"] for s, v in zip(SITES, site_rows)})
        recall[pct] = {}
        for arm in results:
            counts = sum(np.asarray(results[arm][key(s, seed, pct)]["confusion"])
                         for seed in seeds for s in SITES)
            recall[pct][arm] = dict(zip(labels, (counts.diagonal()/counts.sum(1)).tolist()))
    stats = {a: profile(list(table.values())) for a, table in results.items()}
    for arm in results:
        stats[arm]["site_validation_s"] = sum(results[arm][key(site, seeds[0], budgets[0])]
                                               ["site_validation_s"] for site in SITES)
    return dict(checked_heads=check_weights, clips=audit_log["eligible"], sites=audit_log["sites"],
                grouped_fits=sum(map(len, results.values())), profile=stats,
                results=summary, budgets=curves, pooled_recall=recall, missing_training_classes=missing,
                timing=read(out/"timing.json"), development=dev, adaptation=ssl)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify-heads", action="store_true")
    p.add_argument("--tables", type=Path, help="Optional folder for aggregate CSV tables")
    args = p.parse_args()
    report = verify(args.root, args.verify_heads, args.tables)
    write_json(args.root/"report.json", report)
    print(f"Verified {report['grouped_fits']} fits on {report['clips']} clips")
    for pct, row in report["results"]["pooled"].items():
        print(f"{pct:3d}%  A {100*row['A']['mean']:.3f}  B {100*row['B']['mean']:.3f}"
              f"  paired change {row['delta_pp']:+.3f} pp")


if __name__ == "__main__":
    main()
