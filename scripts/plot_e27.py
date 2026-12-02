"""E27 results: all 25 runs of the frame comparison extended from 46.4M to 81.6M env steps.

usage: uv run --with matplotlib --with scipy python scripts/plot_e27.py

Writes to checkpoints/plots/: e27_findings.png (reward and total loss per role and model, frames
and seeds overlaid, as in e26_findings.png, with the extension's start marked),
e27_success.png, e27_summary.csv, and e27_curves.json, e27_finals.json, e27_tests.json behind the
findings page. Prints the paired tests. Changes nothing in the runs. Needs the 25 runs and their
-ext extensions in checkpoints/, which are not in git (see "Final models" in the README).
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, "src")
from cs5446_project.train_common import read_progress  # noqa: E402

C = Path("checkpoints")
OUT = C / "plots"
SEEDS = range(5)
SMOOTH = 20
SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
FRAME_COLOURS = {"t": "#2a78d6", "world": "#eb6834"}
SETS = [  # prefix, label
    ("macro/macro-v2", "Macro, T frame"),
    ("macro/macro-v3", "Macro, world frame"),
    ("subgoal/subgoal-v2", "Continuous, T frame"),
    ("subgoal/subgoal-v3", "Continuous, world frame"),
    ("flat/flat-v4", "Flat, world frame"),
]
GRAPHS = [  # role, model, title, the sets on the graph, where the extension starts (M env steps)
    ("worker", "macro", "Macro worker", [("macro/macro-v2", "t"), ("macro/macro-v3", "world")], 24.0),
    ("worker", "continuous", "Continuous worker", [("subgoal/subgoal-v2", "t"), ("subgoal/subgoal-v3", "world")], 24.0),
    ("planner", "macro", "Macro planner", [("macro/macro-v2", "t"), ("macro/macro-v3", "world")], 22.4),
    ("planner", "continuous", "Continuous planner", [("subgoal/subgoal-v2", "t"), ("subgoal/subgoal-v3", "world")], 22.4),
    ("flat", "flat", "Flat agent", [("flat/flat-v4", "world")], 46.4),
]  # fmt: skip
METRICS = [
    ("reward", "rollout/ep_rew_mean", "Reward per episode"),
    ("loss", "train/loss", "Total loss"),
]
CURVE_POINTS = 240


def evals(run: str) -> dict[str, dict[str, float]]:
    with open(C / f"{run}/eval.csv") as f:
        return {
            r["actions"]: {k: float(v) if v else np.nan for k, v in r.items() if k != "actions"}
            for r in csv.DictReader(f)
        }


def run_series(prefix: str, seed: int, role: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    run = C / f"{prefix}-s{seed}-ext"
    run = run if role == "flat" else run / role
    x_key = "time/env_steps" if role == "planner" else "time/total_timesteps"
    rows = [r for r in read_progress(run) if r.get(key) and r.get(x_key)]
    x = np.array([float(r[x_key]) for r in rows]) / 1e6
    assert np.all(np.diff(x) > 0), f"{run}: steps are not increasing"
    return x, np.array([float(r[key]) for r in rows])


def smooth(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x[SMOOTH - 1 :], np.convolve(y, np.ones(SMOOTH) / SMOOTH, mode="valid")


def at(x: np.ndarray, y: np.ndarray, step: float) -> float:
    return float(y[np.searchsorted(x, step, side="right") - 1])


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titlecolor": INK, "axes.titleweight": "medium", "legend.frameon": False,
})  # fmt: skip
before = {p: [evals(f"{p}-s{s}") for s in SEEDS] for p, _ in SETS}
after = {p: [evals(f"{p}-s{s}-ext") for s in SEEDS] for p, _ in SETS}

# Findings layout: one graph per role and model, as in plot_e26.py; dotted line = extension starts.
fig, axes = plt.subplots(len(METRICS), len(GRAPHS), figsize=(18, 7), squeeze=False)
curves, finals = [], []
for j, (role, model, title, sets, start) in enumerate(GRAPHS):
    for i, (metric, key, _) in enumerate(METRICS):
        for prefix, frame in sets:
            for s in SEEDS:
                x, y = smooth(*run_series(prefix, s, role, key))
                axes[i, j].plot(x, y, color=FRAME_COLOURS[frame], lw=1.1)
                picks = np.unique(np.linspace(0, len(x) - 1, CURVE_POINTS).astype(int))
                curves += [{"role": role, "model": model, "frame": frame, "seed": s, "metric": metric,
                            "step_m": round(float(x[k]), 3), "value": round(float(y[k]), 4)} for k in picks]  # fmt: skip
        axes[i, j].axvline(start, color=MUTED, lw=0.9, ls=":")
        axes[i, j].set_xlabel("Env steps (M)")
    axes[0, j].set_title(title, loc="left")
    for prefix, frame in sets:
        for s in SEEDS:
            xr, yr = smooth(*run_series(prefix, s, role, METRICS[0][1]))
            xl, yl = smooth(*run_series(prefix, s, role, METRICS[1][1]))
            end = xr[-1]
            a, b = after[prefix][s], before[prefix][s]
            finals.append({"role": role, "model": model, "frame": frame, "seed": s,
                           "reward": round(float(yr[-1]), 3), "reward_before": round(at(xr, yr, start), 3),
                           "reward_late_gain": round(float(yr[-1]) - at(xr, yr, end * 0.85), 3),
                           "loss": round(float(yl[-1]), 4), "loss_before": round(at(xl, yl, start), 4),
                           "test_success": round(a["deterministic"]["success_rate"] * 100, 1),
                           "test_success_before": round(b["deterministic"]["success_rate"] * 100, 1),
                           "test_success_sampled": round(a["sampled"]["success_rate"] * 100, 1),
                           "test_success_sampled_before": round(b["sampled"]["success_rate"] * 100, 1),
                           "task_return": round(a["deterministic"]["mean_task_return"], 4),
                           "task_return_before": round(b["deterministic"]["mean_task_return"], 4),
                           "steps": round(a["deterministic"]["mean_steps"], 2),
                           "steps_before": round(b["deterministic"]["mean_steps"], 2)})  # fmt: skip
for i, (_, _, ylabel) in enumerate(METRICS):
    axes[i, 0].set_ylabel(f"{ylabel}\n({SMOOTH}-update mean)")
for frame, name in [("t", "T frame, five seeds"), ("world", "World frame, five seeds")]:
    axes[0, 0].plot([], [], color=FRAME_COLOURS[frame], lw=1.6, label=name)
axes[0, 0].plot([], [], color=MUTED, lw=0.9, ls=":", label="Extension starts")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=3, fontsize=9)
fig.suptitle("Reward and total loss over the extended training: one graph per role and model, frames and seeds overlaid",
             x=0.01, ha="left", fontsize=11, color=INK)  # fmt: skip
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
fig.savefig(OUT / "e27_findings.png", dpi=160)
json.dump(curves, open(OUT / "e27_curves.json", "w"), separators=(",", ":"))
json.dump(finals, open(OUT / "e27_finals.json", "w"), separators=(",", ":"))

# Test success per seed, before and after, one line per seed.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, mode in zip(axes, ["deterministic", "sampled"], strict=True):
    for k, (prefix, _) in enumerate(SETS):
        for s in SEEDS:
            pair = [
                before[prefix][s][mode]["success_rate"] * 100,
                after[prefix][s][mode]["success_rate"] * 100,
            ]
            ax.plot(
                [k - 0.18, k + 0.18], pair, color=MUTED, lw=0.8, marker="o", ms=3.5, mfc="white"
            )
        ax.plot(
            k + 0.3,
            np.mean([after[prefix][s][mode]["success_rate"] * 100 for s in SEEDS]),
            "_",
            ms=14,
            color=INK,
            mew=2,
        )
    ax.set_xticks(range(len(SETS)), [label.replace(", ", "\n") for _, label in SETS])
    ax.set_title(
        f"{mode.capitalize()} actions: 46.4M (left) to 81.6M (right), dash = mean at 81.6M",
        loc="left",
    )
    ax.set_ylim(0, 103)
axes[0].set_ylabel("Test success (%), 200 episodes")
fig.tight_layout()
fig.savefig(OUT / "e27_success.png", dpi=160)

cols = ["success_rate", "mean_task_return", "mean_steps", "mean_final_coverage"]
with open(OUT / "e27_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["set", "seed", "actions", "budget", *cols])
    for prefix, _ in SETS:
        for s in SEEDS:
            for mode in ["deterministic", "sampled"]:
                for budget, ev in [("46.4M", before), ("81.6M", after)]:
                    w.writerow(
                        [
                            prefix.split("/")[1],
                            s,
                            mode,
                            budget,
                            *(f"{ev[prefix][s][mode][c]:.4g}" for c in cols),
                        ]
                    )


def paired(a: list[float], b: list[float]) -> tuple[float, float, int]:
    d = np.array(b) - np.array(a)
    return float(d.mean()), float(stats.ttest_rel(b, a).pvalue), int((d > 0).sum())


def table(
    ev: dict, prefix: str, mode: str, col: str = "success_rate", scale: float = 100.0
) -> list[float]:
    return [ev[prefix][s][mode][col] * scale for s in SEEDS]


tests = []
print("46.4M -> 81.6M, paired across five seeds (points; seeds improved; t-test p)")
for prefix, label in SETS:
    row = {"set": label}
    for mode in ["deterministic", "sampled"]:
        a, b = table(before, prefix, mode), table(after, prefix, mode)
        gain, p, up = paired(a, b)
        row[mode] = {"before": round(np.mean(a), 1), "before_sd": round(np.std(a, ddof=1), 1), "after": round(np.mean(b), 1),
                     "after_sd": round(np.std(b, ddof=1), 1), "gain": round(gain, 1), "p": round(p, 4), "up": up}  # fmt: skip
    a, b = (
        table(before, prefix, "deterministic", "mean_task_return", 1),
        table(after, prefix, "deterministic", "mean_task_return", 1),
    )
    row["task_return"] = {
        "before": round(np.mean(a), 2),
        "after": round(np.mean(b), 2),
        "after_sd": round(np.std(b, ddof=1), 2),
        "p": round(paired(a, b)[1], 4),
    }
    a, b = (
        table(before, prefix, "deterministic", "mean_steps", 1),
        table(after, prefix, "deterministic", "mean_steps", 1),
    )
    row["steps"] = {"before": round(np.mean(a)), "after": round(np.mean(b))}
    tests.append(row)
    d, q = row["deterministic"], row["sampled"]
    print(f"  {label:24s} det {d['before']:5.1f}±{d['before_sd']:<4} -> {d['after']:5.1f}±{d['after_sd']:<4} {d['gain']:+5.1f} {d['up']}/5 p={d['p']:.3f} | "
          f"sam {q['before']:5.1f} -> {q['after']:5.1f} {q['gain']:+5.1f} {q['up']}/5 p={q['p']:.3f} | return {row['task_return']['before']} -> {row['task_return']['after']} p={row['task_return']['p']:.3f} | steps {row['steps']['before']} -> {row['steps']['after']}")  # fmt: skip
print("\nAt 81.6M, paired by seed index (seeds are different runs, the pairing is only by --seed):")
pairs = [
    ("macro/macro-v2", "macro/macro-v3"),
    ("subgoal/subgoal-v2", "subgoal/subgoal-v3"),
    ("macro/macro-v2", "subgoal/subgoal-v2"),
    ("macro/macro-v2", "flat/flat-v4"),
    ("subgoal/subgoal-v2", "flat/flat-v4"),
    ("subgoal/subgoal-v3", "flat/flat-v4"),
]
compare = []
for x, y in pairs:
    r = {"a": x.split("/")[1], "b": y.split("/")[1]}
    for mode in ["deterministic", "sampled"]:
        a, b = table(after, x, mode), table(after, y, mode)
        gain, p, up = paired(b, a)
        r[mode] = {
            "gap": round(gain, 1),
            "p": round(p, 4),
            "a_ahead": up,
            "welch_p": round(float(stats.ttest_ind(a, b, equal_var=False).pvalue), 4),
        }
    compare.append(r)
    print(
        f"  {r['a']} - {r['b']}: det {r['deterministic']['gap']:+.1f} ({r['deterministic']['a_ahead']}/5 ahead, p={r['deterministic']['p']:.4f}, Welch {r['deterministic']['welch_p']:.4f}) | sam {r['sampled']['gap']:+.1f} ({r['sampled']['a_ahead']}/5, p={r['sampled']['p']:.4f}, Welch {r['sampled']['welch_p']:.4f})"
    )
json.dump(
    {"gain": tests, "compare": compare}, open(OUT / "e27_tests.json", "w"), separators=(",", ":")
)
print("\nReward: at the extension's start -> end; gain over the last 15% of each curve")
for role, model, title, sets, _ in GRAPHS:
    for _, frame in sets:
        r = [f for f in finals if f["role"] == role and f["model"] == model and f["frame"] == frame]
        print(
            f"  {title:20s} {frame:5s}",
            " ".join(
                f"s{f['seed']} {f['reward_before']:.2f}>{f['reward']:.2f}({f['reward_late_gain']:+.2f})"
                for f in r
            ),
        )
