"""Rebuild data-integrity checks and reproducible, label-blind nested subsets."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av

from .media import BUDGETS, SITES, ROOT, audit, manifest, recordings, split


def inspect(source):
    with source.open() as f, av.open(f, format="mp4") as video:
        s = video.streams.video[0]
        duration = float(s.duration * s.time_base)
        if (s.width, s.height) != (2688, 1520) or not 599 < duration < 601:
            raise ValueError(f"Unexpected input: {source.name}")
        return dict(path=source.name, width=s.width, height=s.height, seconds=duration,
                    frames=s.frames, fps=float(s.average_rate))


def plans(rows, keep):
    labels = sorted({r["class"] for r in rows})
    plans = {}
    for site in SITES:
        for seed in (234, 235, 236):
            train, test = split(rows, keep, site, seed, 100)
            assert not set(train).intersection(test) and len(train) + len(test) == len(keep)
            counts = {}
            for budget in BUDGETS:
                subset, same = split(rows, keep, site, seed, budget)
                assert subset == train[:len(subset)] and same == test
                counts[str(budget)] = dict(n=len(subset),
                    missing=sorted(set(labels) - {rows[i]["class"] for i in subset}))
            plans[f"{site}-{seed}"] = dict(train_order=train, test=test, budgets=counts)
    return plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "audit")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    rows = manifest()
    keep, report = audit(rows)
    with ThreadPoolExecutor(4) as pool:
        sources = list(pool.map(inspect, recordings()))
    report["big_broiler"] = dict(count=len(sources), seconds=sum(v["seconds"] for v in sources),
                                 frames=sum(v["frames"] for v in sources))
    report["short_clips"] = sum(int(rows[i]["frames"]) < 16 for i in keep)
    report["classes"] = dict(Counter(rows[i]["class"] for i in keep))
    for name, body in (("audit", report), ("recordings", sources), ("splits", plans(rows, keep))):
        (out / (name + ".json")).write_text(json.dumps(body, indent=2), encoding="utf8")
    print(json.dumps({**report, "duplicates": len(report["duplicates"])}, indent=2))


if __name__ == "__main__":
    main()
