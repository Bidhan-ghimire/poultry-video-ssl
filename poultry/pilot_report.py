"""Audit paired development results and summarize completed pilot checkpoints on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from .coverage import BATCH, MILESTONES, POLICY, SEED, timeline
from .devscore import dev_split
from .engine import tensor_digest, write_json
from .jepa import SHA256, WEIGHTS, load_weights
from .media import balanced_pass, recordings
from .probes import metrics


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def differences(new, old):
    """Return paired differences in percentage points, preserving the draw IDs."""
    if new.keys() != old.keys():
        raise ValueError("Label draws differ")
    delta = {k: 100*(new[k] - old[k]) for k in old}
    return dict(pp=delta, mean_pp=mean(delta.values()), sd_pp=stdev(delta.values()),
                max_abs_pp=max(map(abs, delta.values())))


def check_scores(data, classifier, rows, trains, dev):
    if data["dev"] != dev or data["classifier"] != classifier:
        raise ValueError("Changed validation set or probe schedule")
    if set(data["paired"]) != set(map(str, trains)):
        raise ValueError("Unexpected probe seeds")
    labels = sorted({r["class"] for r in rows})
    y = [labels.index(rows[i]["class"]) for i in dev]
    scores = {}
    for seed, train in trains.items():
        record = data["paired"][str(seed)]
        if record["train"] != train or set(train) & set(dev):
            raise ValueError("Changed training draw or overlapping validation set")
        pred = np.array(record["predictions"], dtype="<i8")
        if (pred.shape != (len(dev),) or pred.min() < 0 or pred.max() >= len(labels)
                or hashlib.sha256(pred.tobytes()).hexdigest() != record["predictions_sha256"]):
            raise ValueError("Invalid predictions")
        recomputed = metrics(y, pred, labels)
        if any(record[k] != v for k, v in recomputed.items()):
            raise ValueError("Invalid development metrics")
        scores[str(seed)] = recomputed["macro_f1"]
    if mean(scores.values()) != data["mean_f1"] or stdev(scores.values()) != data["sd_f1"]:
        raise ValueError("Invalid aggregate")
    return scores


def check_history(info, name, sources):
    policy, count = name.split("_")
    count = int(count)
    history = info["history"]
    if (info["name"] != name or len(history) != count or info["base"] != SHA256
            or info["seed"] != SEED or info["batch"] != BATCH
            or info["coverage"] != timeline(sources, count, POLICY[policy])):
        raise ValueError("Incompatible training schedule")
    for epoch, log in enumerate(history):
        jobs = balanced_pass(sources, SEED, epoch, POLICY[policy])
        expected = {w.source.name: w.seconds for w in jobs}
        sizes = [min(BATCH, len(jobs)-i) for i in range(0, len(jobs), BATCH)]
        if log["starts_s"] != expected or sizes != [s["clip_count"] for s in log["steps"]]:
            raise ValueError("Changed window sequence or optimizer schedule")
    gaps = [p["between_epochs_s"] for p in history if p["between_epochs_s"] is not None]
    return dict(**info["coverage"], updates=sum(len(p["steps"]) for p in history),
                train_s=sum(p["epoch_s"] for p in history),
                median_epoch_s=median(p["epoch_s"] for p in history),
                median_gpu_s=median(p["gpu_s"] for p in history),
                median_wait_s=median(p["exposed_wait_s"] for p in history),
                median_worker_s=median(p["decode_worker_s"] for p in history),
                median_gap_s=median(gaps) if gaps else None, gap_count=len(gaps),
                peak_mib=max(p["peak_allocated_mib"] for p in history),
                last_loss=history[-1]["mean_loss"])


def check_controls(fresh, replay):
    for epoch, (a, b) in enumerate(zip(fresh, replay, strict=True)):
        if a["controls_sha256"] != b["controls_sha256"]:
            raise ValueError("Different source order, crops, flips or masks")
        if (a["inputs_sha256"] == b["inputs_sha256"]) != (epoch == 0):
            raise ValueError("Expected only the first pass to share exact input bytes")


def timing(first, repeat, candidate):
    """Bracket the candidate with two baselines. Time savings refer to one run."""
    baseline = median((first, repeat))
    saved = baseline - candidate
    noise = abs(first - repeat)
    return dict(baseline_s=baseline, repeat_spread_s=noise, candidate_s=candidate,
                saved_s=saved, reduction_pct=100*saved/baseline,
                savings_above_spread=saved > noise)


def full_pass(data, results):
    runs = data["runs"]
    names = ["batch_pass2", "batch_pass2_repeat", "batch_pass4"]
    baseline, repeat, candidate = (runs[k] for k in names)
    ref = baseline["epochs"][0]
    for name in names:
        epoch = runs[name]["epochs"][0]
        if (epoch["inputs_sha256"] != ref["inputs_sha256"]
                or [s["clip_count"] for s in epoch["steps"]] != [8]*27+[7]):
            raise ValueError("Unmatched speed comparison")
        if (name in results and runs[name]["fingerprints"]["target_encoder"]
                != results[name]["teacher_sha256"]):
            raise ValueError("Mismatched speed-test teacher")
    summary = timing(*(runs[k]["elapsed_s"] for k in names))
    drift = data["comparisons"]["batch_pass4"]
    control = data["comparisons"]["batch_pass2_repeat"]
    summary["baseline_reproduced"] = control["all_update_samples_equal"] and control["same_final_state"]
    summary["within_repeat_noise"] = (
        all(drift[k] <= control[k] for k in
            ("max_loss_delta", "max_grad_norm_delta", "max_update_norm_delta"))
        and all(v <= repeat["max_weight_delta"][k] for k, v in candidate["max_weight_delta"].items())
        and drift["all_update_samples_equal"] and drift["same_final_state"]
    ) if summary["baseline_reproduced"] else None
    return summary


def summarize(root, verify_teachers=False):
    budget = read(root/"budget.json")
    if budget["original"] != SHA256:
        raise ValueError("Unexpected pretrained model")
    rows, trains, _, dev = dev_split()
    sources = recordings()
    names = ["original"] + [f"{p}_{n}" for n in MILESTONES for p in POLICY if n > 1 or p == "cover"]
    names += ["batch_pass2", "batch_pass4"]
    results, coverage, logs = {}, {}, {}
    classifier = read(root/"original.json")["classifier"]
    for name in names:
        path = root/(name+".json")
        if not path.exists():
            continue
        data = read(path)
        scores = check_scores(data, classifier, rows, trains, dev)
        row = dict(scores=scores, mean_f1=data["mean_f1"], sd_f1=data["sd_f1"],
                   teacher_sha256=data["teacher_sha256"], validation_run_s=data["seconds"])
        if verify_teachers:
            state = load_weights(WEIGHTS if name == "original" else root/(name+".pt"))
            if tensor_digest(state["target_encoder"].values()) != data["teacher_sha256"]:
                raise ValueError(f"Wrong checkpoint for {name}")
            del state
        results[name] = row
        if name.startswith(("cover_", "repeat_")):
            info = read(root/(name+"_training.json"))
            row["training"] = check_history(info, name, sources)
            row["vs_original"] = differences(scores, results["original"]["scores"])
            logs[name] = info["history"]
            if logs[name][0] != logs["cover_1"][0]:
                raise ValueError("Different initial pass")
            if name.startswith("repeat_"):
                n = name.split("_")[1]
                other = f"cover_{n}"
                if other in results:
                    check_controls(logs[other], logs[name])
                    coverage[n] = differences(results[other]["scores"], scores)
    out = dict(results=results, new_minus_replay=coverage, verified_teachers=verify_teachers)
    if (root/"physical.json").exists():
        measures = read(root/"physical.json")["measurements"]
        names = ("batch_2", "batch_repeat", "batch_4")
        if all("wall_s" in measures.get(k, {}) for k in names):
            out["buffered"] = timing(*(measures[k]["wall_s"] for k in names))
    if (root/"throughput.json").exists():
        throughput = read(root/"throughput.json")
        if "batch_pass2_repeat" in throughput["runs"]:
            out["end_to_end"] = full_pass(throughput, results)
    if {"batch_pass2", "batch_pass4"} <= results.keys():
        delta = differences(results["batch_pass4"]["scores"], results["batch_pass2"]["scores"])
        delta["all_within_one_point"] = delta["max_abs_pp"] <= 1 + 1e-10
        out["batch4_minus_batch2"] = delta
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-teachers", action="store_true",
                        help="Also compare each saved teacher with the probed weights")
    args = parser.parse_args()
    summary = summarize(args.root, args.verify_teachers)
    write_json(args.root/"summary.json", summary)
    print("Checkpoint        F1 (%)   SD (pp)   vs original (pp)")
    for name, row in summary["results"].items():
        change = f"{row['vs_original']['mean_pp']:+.2f}" if "vs_original" in row else ""
        print(f"{name:16s} {100*row['mean_f1']:6.2f} {100*row['sd_f1']:9.2f} {change:>12}")
    for n, d in summary["new_minus_replay"].items():
        print(f"Fresh minus repeated times at {n} passes  {d['mean_pp']:+.2f} pp")
    for key in ("buffered", "end_to_end"):
        if key in summary:
            t = summary[key]
            print(f"{key}  {t['saved_s']:+.3f}s saved  baseline spread {t['repeat_spread_s']:.3f}s")
    if "batch4_minus_batch2" in summary:
        d = summary["batch4_minus_batch2"]
        print(f"Microbatch 4 minus 2  {d['mean_pp']:+.2f} pp  max absolute {d['max_abs_pp']:.2f} pp")


if __name__ == "__main__":
    main()
