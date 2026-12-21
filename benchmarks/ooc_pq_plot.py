"""Plot the PQ cache sweep, optionally comparing paged and resident CSR."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.patches import Patch

root = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--paged", action="store_true")
paged = parser.parse_args().paged
stem = "ooc_paged" if paged else "ooc_pq"
with (root / f"{stem}_summary.csv").open() as f:
    rows = list(csv.DictReader(f))

names = {"pq96": "PQ96", "pq64": "PQ64", "pq32": "PQ32", "sq4": "SQ4", "disk": "DiskANN"}
if paged:
    names = {}
    for size in (96, 64, 32):
        names[f"paged-pq{size}"] = f"PQ{size} paged"
        names[f"pq{size}"] = f"PQ{size} resident"
    names["disk"] = "DiskANN"
stride = len(names) + 1
ink, muted, grid = "#142c42", "#40576b", "#e2e9ef"
teal, purple, orange = "#08795f", "#6554bf", "#bf5012"
blue = "#3074a6"
fig, axes = plt.subplots(1, 3, figsize=(13, 9.5) if paged else (12, 7.5), sharey=True,
                         gridspec_kw={"width_ratios": [1, 1, 1.32]})
fig.subplots_adjust(left=.19 if paged else .17, right=.945, top=.814, bottom=.119, wspace=.25)
title = "CCNews search with paged and resident 64-bit graphs" if paged else "CCNews search with product quantization"
fig.text(.025, .935, title, weight="bold", fontsize=21, color=ink)
recalls = [100 * float(r["recall"]) for r in rows]
fig.text(.026, .89, f"495,328 vectors   /   {min(recalls):.2f}–{max(recalls):.2f}% recall@10   /   one caller   /   medians of three trials",
         fontsize=11, color=muted)
axes[0].set_ylim(3 * stride - 1.2, -.65)
for ax, title, limits, ticks in zip(
        axes,
        ["Queries per second", "p95 latency (ms)", "Disk reads per query (KiB)"],
        [(25, 1700), (1, 110), (0, 10600)],
        [[40, 100, 250, 500, 1000], [1, 2, 5, 10, 25, 50], [0, 2000, 4000, 6000, 8000]]):
    if ax != axes[2]:
        ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_yticks([])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=0, colors=muted, labelsize=9)
    ax.set_title(title, fontsize=12, color=ink, weight="bold", loc="left", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=grid, lw=.8)
    for h in [stride - 1, 2 * stride - 1]:
        ax.axhline(h, color=grid, lw=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
for g, cache in enumerate(["192", "128", "64"]):
    axes[0].text(-.79 if paged else -.71, g*stride + (len(names)-1)/2, cache+" MiB", transform=axes[0].get_yaxis_transform(),
                 va="center", color=ink, fontsize=11, weight="bold")
    for i, engine in enumerate(names):
        y = g*stride + i
        r = next(row for row in rows if row["engine"] == engine and row["cache_mib"] == cache)
        axes[0].text(-.045, y, names[engine], transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", color=ink, fontsize=10)
        for ax, key, fmt in zip(axes, ["qps", "p95_ms"], [",.0f", ".2f"]):
            x = float(r[key])
            color = orange if engine == "disk" else teal
            hollow = paged and engine.startswith("pq")
            ax.hlines(y, ax.get_xlim()[0], x, color=color, linewidth=2, alpha=.4)
            ax.scatter(x, y, s=44, edgecolors=color, facecolors="white" if hollow else color,
                       marker="s" if engine == "disk" else "o")
            ax.annotate(format(x, fmt), (x, y), xytext=(7, 0), textcoords="offset points",
                        fontsize=9, va="center", color=ink)
        total = float(r["read_kib_per_query"])
        payload = float(r["payload_kib_per_query"])
        axes[2].barh(y, payload, height=.55, color=orange if engine == "disk" else teal)
        axes[2].barh(y, max(0., total-payload), left=payload, height=.55,
                     color=blue if engine.startswith("paged-") else purple)
        axes[2].annotate(f"{total:,.0f}", (total, y), xytext=(4, 0), textcoords="offset points",
                         va="center", color=ink, fontsize=9)
fig.text(.026, .035, "Throughput and latency use log scales.", color=muted, fontsize=9)
legend = [Patch(color=teal, label="RINND FP32"), Patch(color=purple, label="RINND codes")]
if paged:
    legend.append(Patch(color=blue, label="RINND graph"))
legend.append(Patch(color=orange, label="DiskANN graph and vectors"))
fig.legend(handles=legend,
           bbox_to_anchor=(.97, .017), loc="lower right", ncol=len(legend), frameon=False,
           labelcolor=ink, fontsize=9)
fig.savefig(root / f"{stem}.png", dpi=144, facecolor="white")
