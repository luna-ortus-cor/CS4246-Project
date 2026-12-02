"""Benchmark results of the 25 final models: test split, contained physics, both action modes.

usage: uv run --with matplotlib python scripts/plot_benchmark.py

Reads results/<setup>-s<seed>[-sampled]__test__contained.json, written by
`cs5446-project --benchmark test` (see "Benchmark" in the README), so it needs only the
repository, not checkpoints/. Writes findings/benchmark_test.png and prints the table.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS, OUT = Path("results"), Path("findings")
SEEDS = range(5)
SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
SETUPS = [  # result name prefix, label
    ("macro-t", "Macro, T frame"),
    ("macro-world", "Macro, world frame"),
    ("continuous-t", "Continuous, T frame"),
    ("continuous-world", "Continuous, world frame"),
    ("flat-world", "Flat, world frame"),
]
MODES = {"deterministic": "", "sampled": "-sampled"}


def success(name: str) -> float:
    record = json.loads((RESULTS / f"{name}__test__contained.json").read_text())
    return record["summary"]["success_rate"] * 100


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titlecolor": INK, "axes.titleweight": "medium", "legend.frameon": False,
})  # fmt: skip

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (mode, suffix) in zip(axes, MODES.items(), strict=True):
    print(f"{mode}: success (%) on 500 test episodes")
    for k, (key, label) in enumerate(SETUPS):
        values = [success(f"{key}-s{s}{suffix}") for s in SEEDS]
        offsets = (np.array(SEEDS) - 2) * 0.07
        ax.plot(k + offsets, values, "o", color=MUTED, ms=4.5, mfc="white", mew=1)
        ax.plot(k + 0.3, np.mean(values), "_", ms=14, color=INK, mew=2)
        print(f"  {label:24s} {np.mean(values):5.1f} ± {np.std(values, ddof=1):4.1f}  "
              + " ".join(f"{v:5.1f}" for v in values))  # fmt: skip
    ax.set_xticks(range(len(SETUPS)), [label.replace(", ", "\n") for _, label in SETUPS])
    ax.set_title(f"{mode.capitalize()} actions: one dot per seed, dash = mean", loc="left")
    ax.set_ylim(0, 103)
axes[0].set_ylabel("Benchmark success (%), 500 test episodes")
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "benchmark_test.png", dpi=160)
