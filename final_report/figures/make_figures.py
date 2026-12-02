"""Builds the report's figures and a summary CSV from results/ (bench-v1, commands-v1).

Run from the repo root:  uv run --with matplotlib python final_report/figures/make_figures.py
Writes final_report/figures/*.pdf and results_summary.csv. Every number comes from the
result files except the command-interface study (interface_study.csv, see its header).
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, OUT = ROOT / "results", Path(__file__).resolve().parent
TEST100 = range(100_000, 100_100)

# Palette (validated: 3 categorical slots, all-pairs CVD-safe on a light surface) + neutrals.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b2"
FAMILY = {  # colour + marker: identity never relies on colour alone
    "Reference / oracle": (AQUA, "D"),
    "LLM planner": (ORANGE, "s"),
    "Learned hierarchy (RL)": (BLUE, "o"),
    "Flat RL": (BLUE, "^"),
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "legend.frameon": False,
    }
)


def load(name: str, sub: str = "") -> dict:
    return json.loads((RESULTS / sub / f"{name}.json").read_text())


def runs(pattern: str, sub: str = "") -> list[dict]:
    """All deterministic test-split runs whose name matches `pattern` (one per training run)."""
    out = []
    for p in sorted((RESULTS / sub).glob("*__test__contained.json")):
        r = json.loads(p.read_text())
        if re.fullmatch(pattern, r["name"]):
            out.append(r)
    return out


def success(r: dict, seeds=None) -> float:
    eps = [e for e in r["per_episode"] if seeds is None or e["seed"] in seeds]
    return float(np.mean([e["success"] for e in eps]))


def mean_over(rs: list[dict], key: str, only_success: bool = True) -> float:
    vals = [
        e[key]
        for r in rs
        for e in r["per_episode"]
        if key in e and (e["success"] or not only_success)
    ]
    return float(np.mean(vals)) if vals else float("nan")


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# Arms of the final table: (label, family, name regex, training env steps or None)
ARMS = [
    ("Scripted flat controller", "Reference / oracle", r"scripted-flat", None),
    ("Greedy + CEM in true simulator*", "Reference / oracle", r"greedy-cem", None),
    ("Greedy + scripted worker", "Reference / oracle", r"greedy-oracle-scripted", None),
    ("Greedy + PPO worker (T frame)", "Reference / oracle", r"greedy-ppoworker-t-s\d", 48.0e6),
    ("LLM zero-shot + scripted worker", "LLM planner", r"hierarchical-zeroshotllm-scripted", 0),
    ("PPO continuous-subgoal, T frame", "Learned hierarchy (RL)", r"continuous-t-s\d", 81.6e6),
    ("PPO macro-command, T frame", "Learned hierarchy (RL)", r"macro-t-s\d", 81.6e6),
    (
        "PPO continuous-subgoal, world frame",
        "Learned hierarchy (RL)",
        r"continuous-world-s\d",
        81.6e6,
    ),
    ("PPO macro-command, world frame", "Learned hierarchy (RL)", r"macro-world-s\d", 81.6e6),
    ("TD3 hierarchy, joint + HAC", "Learned hierarchy (RL)", r"hrl-hac", 0.4e6),
    ("TD3 hierarchy, frozen child", "Learned hierarchy (RL)", r"hrl-frozen", 0.4e6),
    ("TD3 hierarchy, joint + HIRO", "Learned hierarchy (RL)", r"hrl-hiro", 0.4e6),
    ("TD3 hierarchy, joint, no relabelling", "Learned hierarchy (RL)", r"hrl-none", 0.4e6),
    ("SAC flat, task reward, 5M", "Flat RL", r"sac-flat-norm-task-5m-seed\d", 5e6),
    ("SAC flat, task reward, 3M", "Flat RL", r"sac-flat-norm-task-seed\d", 3e6),
    ("PPO flat (bounded moves)", "Flat RL", r"flat-world-s\d", 81.6e6),
    ("SAC flat, gym-pusht reward, 3M", "Flat RL", r"sac-flat-norm-seed\d", 3e6),
    ("PPO flat (SB3 defaults), 10M", "Flat RL", r"ppo-flat-norm-task-seed\d", 10e6),
]


def table_rows() -> list[dict]:
    rows = []
    for label, fam, pat, budget in ARMS:
        rs = runs(pat)
        assert rs, f"no results for {pat}"
        s = np.array([success(r) for r in rs]) * 100
        rows.append(
            {
                "label": label,
                "family": fam,
                "runs": len(rs),
                "success_mean": s.mean(),
                "success_sd": s.std(ddof=1) if len(rs) > 1 else float("nan"),
                "success_min": s.min(),
                "success_max": s.max(),
                "per_run": s.tolist(),
                "test100": 100 * np.mean([success(r, TEST100) for r in rs]),
                "steps_to_success": mean_over(rs, "steps"),
                "decisions_to_success": mean_over(rs, "decisions"),
                "planner_ms": np.mean(
                    [r["summary"].get("mean_planner_latency_ms") or np.nan for r in rs]
                ),
                "budget": budget,
            }
        )
    return rows


def fig_results(rows):
    rows = sorted(rows, key=lambda r: r["success_mean"])
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for i, r in enumerate(rows):
        c, m = FAMILY[r["family"]]
        ax.scatter(
            r["per_run"],
            [i] * len(r["per_run"]),
            s=14,
            color=c,
            marker=m,
            alpha=0.45,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            [r["success_mean"]],
            [i],
            s=46,
            color=c,
            marker=m,
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
        )
        ax.text(104, i, f"{r['success_mean']:.1f}", va="center", ha="left", fontsize=7.5, color=INK)
    ax.set_yticks(
        range(len(rows)),
        [r["label"] + (f"  (n={r['runs']})" if r["runs"] > 1 else "") for r in rows],
    )
    ax.set_xlim(-2, 102)
    ax.set_xlabel("Success rate on the test split (%, 500 episodes per run)")
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], color=c, marker=m, ls="", markersize=6, label=f)
        for f, (c, m) in FAMILY.items()
    ]
    ax.text(104, len(rows) - 0.35, "mean", fontsize=7, color=INK2, ha="left")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.03, 0.42), fontsize=7.5)
    fig.savefig(OUT / "fig_results.pdf")


def fig_interface():
    with open(OUT / "interface_study.csv") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    rows = rows[::-1]
    y = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(
        1,
        2,
        figsize=(6.2, 2.9),
        sharey=True,
        gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.08},
    )
    colors = [BLUE if r["key"] == "G60" else MUTED for r in rows]
    a1.barh(y, [100 * float(r["success"]) for r in rows], color=colors, height=0.62)
    a2.barh(y, [float(r["decisions_to_success"]) for r in rows], color=colors, height=0.62)
    for i, r in enumerate(rows):
        a1.text(
            100 * float(r["success"]) + 1.5,
            i,
            f"{100 * float(r['success']):.0f}",
            va="center",
            fontsize=7.5,
            color=INK2,
        )
        a2.text(
            float(r["decisions_to_success"]) + 0.6,
            i,
            f"{float(r['decisions_to_success']):.0f}",
            va="center",
            fontsize=7.5,
            color=INK2,
        )
    a1.set_yticks(y, [f"{r['key']}: {r['label']}  [{r['n_commands']}]" for r in rows], fontsize=7)
    a1.set_xlim(0, 112)
    a1.set_xlabel("Oracle success (%)")
    a2.set_xlim(0, 42)
    a2.set_xlabel("Decisions per successful episode")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig_interface.pdf")


def fig_planner_worker():
    s0 = lambda n, sub="": load(n, sub)
    cells = {  # (worker, planner) -> result file, all scored on test100 episodes
        ("Scripted worker", "Greedy"): s0("greedy-oracle-scripted__test__contained"),
        ("Scripted worker", "LLM zero-shot"): s0(
            "hierarchical-zeroshotllm-scripted__test__contained"
        ),
        ("PPO worker, run 0", "Greedy"): s0("greedy-ppoworker-t-s0__test__contained"),
        ("PPO worker, run 0", "LLM zero-shot"): s0(
            "zeroshotllm-ppoworker-t-s0__test100__contained"
        ),
        ("PPO worker, run 0", "PPO planner"): s0(
            "neural-ppoworker-t-s0__test__contained", "rescore"
        ),
        ("CEM, true simulator*", "Greedy"): s0("greedy-cem__test__contained"),
    }
    workers = ["Scripted worker", "PPO worker, run 0", "CEM, true simulator*"]
    planners = [("Greedy", AQUA, ""), ("LLM zero-shot", ORANGE, "//"), ("PPO planner", BLUE, "")]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    w = 0.26
    for j, (p, c, hatch) in enumerate(planners):
        for i, wk in enumerate(workers):
            x = i + (j - 1) * w
            r = cells.get((wk, p))
            if r is None:
                ax.text(
                    x,
                    3,
                    "not run",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=MUTED,
                )
                continue
            v = success(r, TEST100)
            lo, hi = wilson(v, 100)
            ax.bar(
                x,
                100 * v,
                w * 0.92,
                color=c,
                hatch=hatch,
                edgecolor="white",
                linewidth=0.8,
                label=p if i == 1 or (i == 0 and p != "PPO planner") else None,
            )
            ax.errorbar(
                x, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK2, lw=0.8, capsize=2
            )
            ax.text(x, 100 * hi + 1.5, f"{100 * v:.0f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(3), workers)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success on test100 (%)")
    ax.grid(axis="x", visible=False)
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(
        uniq.values(),
        uniq.keys(),
        loc="upper center",
        ncol=3,
        fontsize=7.5,
        bbox_to_anchor=(0.5, 1.18),
    )
    fig.savefig(OUT / "fig_planner_worker.pdf")


def fig_budget(rows):
    labels = {  # label -> (short text, label x multiplier, label y)
        "SAC flat, task reward, 5M": ("SAC flat, 5M", 1.15, 95.1),
        "SAC flat, task reward, 3M": ("SAC flat, 3M", 1.15, 74.2),
        "SAC flat, gym-pusht reward, 3M": ("SAC flat, gym-pusht reward", 1.15, 11.0),
        "PPO flat (SB3 defaults), 10M": ("PPO flat, SB3 defaults", 1.15, 0.5),
        "PPO continuous-subgoal, T frame": ("continuous-subgoal, T frame", 1.18, 96.5),
        "PPO macro-command, T frame": ("macro-command, T frame", 1.18, 87.5),
        "PPO continuous-subgoal, world frame": ("continuous-subgoal, world frame", 1.18, 76.0),
        "PPO flat (bounded moves)": ("flat PPO (bounded moves)", 1.18, 67.5),
        "PPO macro-command, world frame": ("macro-command, world frame", 1.18, 35.4),
        "TD3 hierarchy, joint + HAC": ("TD3: joint + HAC", 1.25, 76.5),
        "TD3 hierarchy, frozen child": ("TD3: frozen child", 1.25, 69.4),
        "TD3 hierarchy, joint + HIRO": ("TD3: joint + HIRO", 1.25, 62.3),
        "TD3 hierarchy, joint, no relabelling": ("TD3: joint, no fix", 1.25, 25.4),
    }
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for r in rows:
        if r["label"] not in labels:
            continue
        c, m = FAMILY[r["family"]]
        sd = 0 if math.isnan(r["success_sd"]) else r["success_sd"]
        ax.errorbar(
            r["budget"],
            r["success_mean"],
            yerr=sd,
            fmt=m,
            color=c,
            ms=6,
            lw=0.9,
            capsize=2,
            mec="white",
            mew=0.8,
        )
        text, dx, ty = labels[r["label"]]
        ax.text(r["budget"] * dx, ty, text, fontsize=6.8, color=INK2, va="center", ha="left")
    ax.axhline(81.4, color=ORANGE, lw=1, ls="--")
    ax.text(2.7e5, 85, "LLM zero-shot planner, no training: 81.4", color=INK2, fontsize=6.8)
    ax.set_xscale("log")
    ax.set_xlim(2.5e5, 6.0e8)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Training budget (environment steps, log scale)")
    ax.set_ylabel("Test success (%)")
    handles = [
        plt.Line2D([], [], color=FAMILY[f][0], marker=FAMILY[f][1], ls="", markersize=6, label=f)
        for f in ("Learned hierarchy (RL)", "Flat RL")
    ]
    handles.append(plt.Line2D([], [], color=ORANGE, ls="--", label="LLM planner (no training)"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.30, 0.40), fontsize=7.2)
    fig.savefig(OUT / "fig_budget.pdf")


def fig_env(seed: int = 100_007):
    """Three frames of the scripted controller solving one test episode (contained physics)."""
    from cs5446_project import agents as _agents  # noqa: F401  (registers the agents)
    from cs5446_project import benchmark, registry
    from cs5446_project.rollout import run_episode

    env = benchmark.make_benchmark_env()
    env.unwrapped.render_mode = "rgb_array"
    _, info0 = env.reset(seed=seed)
    agent = registry.build_agent(env, agent="scripted")
    r = run_episode(env, agent, seed=seed, record_frames=True, record_transitions=True)
    env.close()
    hz = benchmark.PHYSICS["contained"].control_hz
    picks = [0, len(r.frames) // 2, len(r.frames) - 1]
    covs = [r.transitions[0]["coverage"], r.transitions[picks[1]]["coverage"], r.final_coverage]
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.25))
    for ax, k, c in zip(axes, picks, covs):
        ax.imshow(r.frames[k])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
        ax.set_title(f"t = {k / hz:.1f} s, coverage {c:.0%}", fontsize=8, color=INK)
    scale = r.frames[0].shape[0] / 512
    px = lambda xy: (xy[0] * scale, xy[1] * scale)
    a0 = axes[0]
    style = dict(
        fontsize=7.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, lw=0.6),
    )

    def com(pose):  # centre of mass of the T: body origin + R(theta) @ (0, 45)
        x, y, th = pose
        return (x - 45 * math.sin(th), y + 45 * math.cos(th))

    a0.annotate("pusher", px(info0["pos_agent"]), xytext=(330, 60), **style)
    a0.annotate("T block", px(com(info0["block_pose"])), xytext=(500, 420), **style)
    a0.annotate("goal", px(com(info0["goal_pose"])), xytext=(20, 640), **style)
    fig.savefig(OUT / "fig_env.pdf")


if __name__ == "__main__":
    rows = table_rows()
    with open(OUT / "results_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "per_run"])
        w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != "per_run"} for r in rows])
    for r in rows:
        print(
            f"{r['label']:40s} n={r['runs']} {r['success_mean']:5.1f} ±{r['success_sd']:4.1f} "
            f"[{r['success_min']:.0f}-{r['success_max']:.0f}] t100={r['test100']:5.1f} "
            f"steps={r['steps_to_success']:5.0f} dec={r['decisions_to_success']:5.1f} ms={r['planner_ms']:.0f}"
        )
    fig_results(rows)
    fig_interface()
    fig_planner_worker()
    fig_budget(rows)
    fig_env()
    print("figures written to", OUT)
