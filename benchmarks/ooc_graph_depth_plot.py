"""Render the graph read depth measurements. Run after --summarize."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--refill", action="store_true")
refill = parser.parse_args().refill
stem = "ooc_graph_refill" if refill else "ooc_graph_depth"
with (root / f"{stem}_summary.csv").open() as stream:
    rows = list(csv.DictReader(stream))

ink, muted, grid = "#172e42", "#435b70", "#e2e9ef"
teal, blue, light, orange = "#08795f", "#295b95", "#8cb8df", "#bd5016"
fig, axes = plt.subplots(1, 3, figsize=(12, 6.6), sharey=True,
                         gridspec_kw={"width_ratios": [1.15, 1, 1.3]})
fig.subplots_adjust(left=.167, right=.956, top=.775, bottom=.176, wspace=.21)
title = "Batched and continuously refilled graph reads" if refill else "Concurrent graph reads on CCNews"
fig.text(.032, .913, title, weight="bold", fontsize=21, color=ink)
recalls = [float(row["recall"])*100 for row in rows]
subtitle = "CCNews    /    depth 2    /    " if refill else ""
fig.text(.033, .855, subtitle + f"64 MiB index cache    /    {min(recalls):.2f}–{max(recalls):.2f}% recall@10"
         f"    /    one caller    /    medians of {rows[0]['trials']} trials",
         fontsize=11, color=muted)
stride = 4 if refill else 5
axes[0].set_ylim(2 * stride + .8, -.65)
limits, steps = ([540, 16, 2160], [100, 4, 500]) if refill else ([540, 18, 3400], [100, 4, 1000])
for ax, title, limit, step in zip(axes,
        ["Queries per second", "p95 latency (ms)", "Disk reads per query (KiB)"],
        limits, steps):
    ax.set_xlim(0, limit)
    ticks = range(0, limit, step)
    ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
    ax.set_yticks([])
    ax.tick_params(length=0, colors=muted, labelsize=9)
    ax.set_title(title, fontsize=12, color=ink, weight="bold", loc="left", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.8, color=grid)
    for y in [stride - 1, 2 * stride - 1]:
        ax.axhline(y, color=grid)
    for spine in ax.spines.values():
        spine.set_visible(False)

for i, row in enumerate(rows):
    name = row["engine"]
    disk = name == "disk"
    depth = int(row["graph_depth"] or 0)
    y = i + i // (stride - 1)
    policy = row.get("policy") or ("serial" if depth == 1 else f"depth {depth}")
    label = "DiskANN" if disk else f"{name.upper()}   {policy}"
    color = orange if disk else teal
    axes[0].text(-.055, y, label, transform=axes[0].get_yaxis_transform(),
                 ha="right", va="center", fontsize=10, color=ink,
                 weight="bold" if depth == 2 else "normal")
    for ax, key, fmt in zip(axes, ["qps", "p95_ms"], [".1f", ".2f"]):
        value = float(row[key])
        end = value
        if key == "qps":
            end = float(row["max_qps"])
            ax.hlines(y, float(row["min_qps"]), end, color=color, lw=3, alpha=.5)
        ax.scatter(value, y, s=48, color=color, marker="s" if disk else "o", zorder=3)
        ax.annotate(format(value, fmt), (end, y), xytext=(8, 0), textcoords="offset points",
                    color=ink, fontsize=9, va="center")
    total = float(row["read_kib_per_query"])
    payload = float(row["payload_kib_per_query"])
    axes[2].barh(y, payload, height=.54, color=orange if disk else teal)
    if not disk:
        demand = float(row["demand_reads_per_query"])
        ahead = float(row["speculative_reads_per_query"])
        split = (total-payload) * demand/(demand+ahead)
        axes[2].barh(y, split, left=payload, height=.54, color=blue)
        axes[2].barh(y, total-payload-split, left=payload+split, height=.54, color=light)
    axes[2].annotate(f"{total:,.0f}", (total, y), xytext=(5, 0), textcoords="offset points",
                     color=ink, fontsize=9, va="center")
fig.text(.033, .056, "Lines show the observed QPS range.", color=muted, fontsize=9)
fig.legend(handles=[Patch(color=teal, label="FP32"), Patch(color=blue, label="Demand graph"),
                    Patch(color=light, label="Speculative graph"), Patch(color=orange, label="DiskANN combined")],
           bbox_to_anchor=(.965, .036), loc="lower right", ncol=4, frameon=False,
           labelcolor=ink, fontsize=9)
fig.savefig(root / f"{stem}.png", dpi=144, facecolor="white")
