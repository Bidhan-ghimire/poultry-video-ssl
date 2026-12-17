"""Render the two prespecified comparisons from the verified aggregate report."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(report, path):
    scores = report["results"]
    blue, teal, ink = "#31528d", "#067461", "#162e43"
    grey, grid, rust = "#506476", "#dce4e9", "#ac4628"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": grey, "ytick.color": grey,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig = plt.figure(figsize=(12.5, 5.7))
    left = fig.add_axes([.069, .201, .426, .568])
    right = fig.add_axes([.62, .201, .306, .568])
    fig.text(.035, .914, "ChickenAct  /  Pooled macro-F1", fontsize=15, weight="bold")
    fig.text(.035, .855, "Mean across three label draws, all four site groups", color=grey)
    fig.text(.553, .914, "Change at 10% labels", fontsize=15, weight="bold")
    fig.text(.553, .855, "Adapted minus original, by held-out site group", color=grey)
    for ax in (left, right):
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
    x = sorted(map(int, scores["pooled"]))
    left.set_xscale("log")
    left.set_xlim(.88, 114)
    left.set_xticks(x, [f"{i}%" for i in x])
    left.minorticks_off()
    left.grid(axis="y", color=grid, linewidth=.9)
    low = min(r[a]["mean"]*100 for r in scores["pooled"].values() for a in ("A", "B"))
    high = max(r[a]["mean"]*100 for r in scores["pooled"].values() for a in ("A", "B"))
    left.set_ylim(math.floor((low-3)/10)*10, math.ceil((high+3)/5)*5)
    left.yaxis.set_major_formatter("{x:.0f}%")
    left.set_xlabel("Share of training clips labeled (log scale)", labelpad=13)
    target = 100*scores["target"]
    left.axhline(target, color=grey, linestyle=(0, (4, 4)), linewidth=1.25)
    left.text(1.0, target+1.1, f"Target  {target:.2f}%", ha="left", va="bottom", color=grey)
    for arm, name, color, marker, style in (("A", "Original V-JEPA", blue, "o", "-"),
                                            ("B", "Big Broiler adaptation", teal, "s", "--")):
        y = [100*scores["pooled"][str(i)][arm]["mean"] for i in x]
        left.plot(x, y, marker=marker, color=color, linestyle=style, linewidth=2.2,
                  label=name, markersize=7, markerfacecolor="white" if arm=="A" else color,
                  markeredgewidth=1.8)
    left.legend(loc="lower right", fontsize=10, frameon=False, handlelength=3, labelspacing=.7)
    sites = ["JARTU", "F02", "F03", "F04"]
    changes = [scores["site_scores"][site+"-10"]["paired_delta_pp"] for site in sites]
    changes.append([sum(seq)/len(seq) for seq in zip(*changes, strict=True)])
    right.set_yticks([4, 3, 2, 1, 0], sites+["Mean"])
    right.set_ylim(-.55, 4.55)
    right.grid(axis="x", color=grid, linewidth=.9)
    right.axvline(0, color="#8194a2", linewidth=1.2)
    right.axhline(.5, color=grid, linewidth=1)
    right.set_xlabel("Macro-F1 difference (percentage points)", labelpad=13)
    for y, values in zip(range(4, -1, -1), changes, strict=True):
        avg = sum(values)/len(values)
        color = teal if avg >= 0 else rust
        right.plot([min(values), max(values)], [y, y], color=color, linewidth=2, alpha=.6)
        right.scatter(values, [y]*len(values), s=22, color=color, zorder=4)
        right.scatter(avg, y, s=90, marker="D", color=color, zorder=5,
                      edgecolors="white", linewidth=1)
        right.text(1.02, y, f"{avg:+.2f}", color=color, va="center",
                   transform=right.get_yaxis_transform(), weight="bold")
    right.margins(x=.085)
    right.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
    fig.text(.035, .041, "Target = original full-label score minus 2 points.", color=grey, fontsize=10)
    fig.text(.553, .041, "Dots show the three draws. Diamonds show their mean.", color=grey, fontsize=10)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text(encoding="utf8")), args.image)


if __name__ == "__main__":
    main()
