"""Render the three measured quantities from the CCNews budget summary."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).parent
with (ROOT / "ooc_cache_budget_summary.csv").open() as f:
    rows = list(csv.DictReader(f))

series = [
    ("sq4", "RINND SQ4", "#08795f", "o"),
    ("sq8", "RINND SQ8", "#5547be", "^"),
    ("disk", "DiskANN R64", "#c45411", "s"),
]
metrics = [
    ("qps", "Queries per second", [50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000]),
    ("p95_ms", "p95 latency (ms)", [.1, .25, .5, 1, 2.5, 5, 10, 25, 50]),
    ("read_kib_per_query", "Disk reads per query (KiB)", [0, 50, 100, 250, 500, 1000, 2500, 5000, 10000]),
]
ink = "#172c42"
muted = "#506175"
fig, axes = plt.subplots(3, 1, figsize=(11.4, 10.2), sharex=True)
fig.subplots_adjust(left=.097, right=.965, top=.84, bottom=.105, hspace=.35)
fig.text(.033, .954, "CCNews search under smaller cache budgets", color=ink,
         fontsize=21, weight="bold")
fig.text(.034, .922, "495,328 vectors   /   700 queries per trial   /   95.41–95.64% recall@10   /   medians of three trials",
         color=muted, fontsize=11)
for ax, (field, title, ticks) in zip(axes, metrics):
    ax.set_xscale("log", base=2)
    ax.set_xlim(2200, 60)
    if field == "read_kib_per_query":
        ax.set_yscale("symlog", linthresh=100)
        ax.set_ylim(-5, 12000)
    else:
        ax.set_yscale("log")
        ax.set_ylim(ticks[0]*.87, ticks[-1]*1.18)
    ax.set_title(title, loc="left", pad=8, color=ink, fontsize=12, weight="bold")
    ax.grid(axis="y", color="#e0e6ee", lw=.75)
    ax.grid(axis="x", color="#edf0f5", lw=.7)
    ax.set_axisbelow(True)
    ax.set_yticks(ticks, [f"{v:,}" for v in ticks])
    ax.tick_params(colors=muted, labelsize=9, length=0, pad=6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    for edge in ax.spines.values():
        edge.set_visible(False)
    for cutoff, color in ((234.984375, series[0][2]), (416.375, series[1][2])):
        ax.axvline(cutoff, color=color, linestyle=(0, (3, 3)), linewidth=1.2, alpha=.65)
    for name, label, color, marker in series:
        group = [r for r in rows if r["engine"] == name]
        x = [float(r["cache_mib"]) for r in group]
        y = [float(r[field]) for r in group]
        ax.plot(x, y, color=color, marker=marker, markersize=6, markeredgewidth=.7,
                markeredgecolor="white", linewidth=2.15, label=label)
xlabels = [2048, 1024, 512, 384, 320, 256, 192, 128, 64]
axes[-1].set_xticks(xlabels, [f"{x:,}" for x in xlabels])
axes[-1].set_xlabel("Index cache budget (MiB)  →  smaller", labelpad=10, color=ink, fontsize=11)
axes[0].legend(loc="lower right", bbox_to_anchor=(1.013, 1.002), ncol=3, frameon=False,
               labelcolor=ink, fontsize=10)
fig.text(.034, .022, "Dashed lines mark when graph and codes fit for SQ8 (416.4 MiB) and SQ4 (235.0 MiB). "
         "Log scales except near zero for reads.", fontsize=9, color=muted)
fig.savefig(ROOT / "ooc_cache_budget.png", dpi=144, facecolor="white")
