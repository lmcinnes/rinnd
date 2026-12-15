"""Plot the results of performance_page.py for the documentation.

Usage::

    python benchmarks/plot_performance_page.py benchmarks/performance_page_results.jsonl docs/images
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "yahoo-minilm-384-normalized": "yahoo-minilm-384",
    "imagenet-clip-512-normalized": "imagenet-clip-512",
    "landmark-dino-768-cosine": "landmark-dino-768",
    "yandex-200-cosine": "yandex-200 (out of distribution)",
}
COLORS = {"rinnd": "#d95f02", "pynndescent": "#1b9e77"}
LABELS = {"rinnd": "RINND", "pynndescent": "PyNNDescent"}


def main():
    records = [json.loads(line) for line in open(sys.argv[1])]
    out = Path(sys.argv[2])

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, (dataset, title) in zip(axes.flat, NAMES.items()):
        for record in records:
            if record["dataset"] != dataset or record["quantization"]:
                continue
            curve = record["curve"]
            axis.plot(
                [point["recall"] for point in curve],
                [point["qps"] for point in curve],
                "o-",
                color=COLORS[record["library"]],
                label=LABELS[record["library"]],
            )
        axis.set_title(title)
        axis.set_yscale("log")
        axis.set_xlabel("Recall@10")
        axis.set_ylabel("Queries per second")
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(out / "performance_queries.png", dpi=100)

    figure, axis = plt.subplots(figsize=(9, 4.5))
    width = 0.35
    for offset, library in ((-width / 2, "rinnd"), (width / 2, "pynndescent")):
        builds, prepares = [], []
        for dataset in NAMES:
            record = next(
                r for r in records if r["dataset"] == dataset and r["library"] == library and not r["quantization"]
            )
            builds.append(record["build_seconds"])
            prepares.append(record["prepare_seconds"])
        positions = [i + offset for i in range(len(NAMES))]
        axis.bar(positions, builds, width, color=COLORS[library], label=f"{LABELS[library]} build")
        axis.bar(positions, prepares, width, bottom=builds, color=COLORS[library], alpha=0.45,
                 label=f"{LABELS[library]} prepare")
    axis.set_xticks(range(len(NAMES)))
    axis.set_xticklabels([name.split(" ")[0] for name in NAMES.values()])
    axis.set_ylabel("Seconds (8 threads)")
    axis.legend()
    axis.grid(alpha=0.3, axis="y")
    figure.tight_layout()
    figure.savefig(out / "performance_build.png", dpi=100)


if __name__ == "__main__":
    main()
