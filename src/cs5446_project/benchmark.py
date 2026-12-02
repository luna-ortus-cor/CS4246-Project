"""Shared benchmark: fixed seed splits, env settings and result files.

Every approach is scored on the same episodes under the same conditions, so
results are directly comparable. Run it through the CLI:

    uv run cs5446-project --agent hierarchical --planner greedy --worker scripted --benchmark dev
    uv run cs5446-project --agent scripted --benchmark test --processes 4
    uv run python -m cs5446_project.benchmark table            # compare all runs in results/

or from training code, with a function that builds the agent for an env:

    from cs5446_project.benchmark import run_benchmark
    run_benchmark(lambda env: MyAgent(env.observation_space, env.action_space), name="my-agent")

Splits (frozen, see `SPLITS`; a seed fixes the T's start pose and the agent's
RNG):

- train: seeds 0-99,999. Training and data collection; use freely.
- dev: seeds 200,000-200,099. Tuning: prompts, hyperparameters, checkpoints.
- test: seeds 100,000-100,499. Final numbers only; never tune against it.
- test100: the first 100 test seeds, for expensive arms (e.g. large LLMs).
  Always label it as such.

Conditions (frozen, see `PHYSICS`): 300 env steps at 10 Hz (30 s), the frozen
command interface (`commands.VERSION`), and either "contained" physics
(primary, `CONTAIN_BLOCK = True`) or "original" gym-pusht physics (for
comparison with published Push-T numbers). The observation type is free,
since it doesn't change the task.

Each run writes `results/<name>__<split>__<physics>.json` with the summary,
per-episode metrics and metadata (git commit, command version, settings, and
anything passed as `metadata`, e.g. an LLM's model id).

Attributes:
    VERSION: Benchmark version; bump it if splits or conditions change.
    SPLITS: The seed splits by name.
    PHYSICS: The allowed env settings by name.
    RESULTS_DIR: Default output folder.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import functools
import json
import multiprocessing as mp
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from cs5446_project import commands
from cs5446_project.agents.base import Agent
from cs5446_project.env import make_env
from cs5446_project.rollout import EpisodeResult, run_episode, summarize

VERSION = "bench-v1"
RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class Split:
    """A contiguous range of episode seeds.

    Attributes:
        name: Split name, used in result file names.
        first_seed: Seed of the first episode.
        episodes: Number of episodes.
    """

    name: str
    first_seed: int
    episodes: int

    @property
    def seeds(self) -> range:
        """The split's seeds, in order."""
        return range(self.first_seed, self.first_seed + self.episodes)


SPLITS: dict[str, Split] = {
    "train": Split("train", 0, 100_000),
    "dev": Split("dev", 200_000, 100),
    "test": Split("test", 100_000, 500),
    "test100": Split("test100", 100_000, 100),
}


@dataclass(frozen=True)
class EnvSettings:
    """Env conditions shared by every benchmark run.

    Attributes:
        max_episode_steps: Time limit in env steps.
        control_hz: Actions per second.
        contain_block: Whether the T is kept inside the walls.
    """

    max_episode_steps: int = 300
    control_hz: int = 10
    contain_block: bool = True


PHYSICS: dict[str, EnvSettings] = {
    "contained": EnvSettings(contain_block=True),
    "original": EnvSettings(contain_block=False),
}

AgentFactory = Callable[[gym.Env], Agent]


def make_benchmark_env(physics: str = "contained", obs_type: str = "state") -> gym.Env:
    """Creates an env with the benchmark's fixed settings.

    Args:
        physics: A key of `PHYSICS`.
        obs_type: Observation type; free to choose (see `env.OBS_TYPES`).

    Returns:
        The env, from `make_env`.
    """
    s = PHYSICS[physics]
    return make_env(
        obs_type=obs_type,
        max_episode_steps=s.max_episode_steps,
        control_hz=s.control_hz,
        contain_block=s.contain_block,
    )


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


class _LocalCounter:
    """Stand-in for the shared progress counter when running in one process."""

    def __init__(self):
        self.value = 0


def _report(progress, r: EpisodeResult, stats: dict) -> None:
    """Prints one progress line after an episode (`progress` from `run_benchmark`)."""
    done, ok, lock, total, t0 = progress
    with lock:
        done.value += 1
        ok.value += int(r.success)
        n, k = done.value, ok.value
    elapsed = time.time() - t0
    eta = elapsed / n * (total - n)
    dec = f" decisions={stats['decisions']:<3}" if "decisions" in stats else ""
    print(
        f"[{n:>3}/{total}] seed={r.seed} success={r.success!s:<5} steps={r.steps:<3}{dec} "
        f"| running success {k / n:.1%} | {elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left",
        flush=True,
    )


def _run_seeds(
    make_agent: AgentFactory, physics: str, obs_type: str, seeds: list[int], progress=None
) -> list[tuple[EpisodeResult, dict]]:
    env = make_benchmark_env(physics, obs_type)
    agent = make_agent(env)
    out = []
    for seed in seeds:
        r = run_episode(env, agent, seed=seed)
        stats = dict(agent.episode_stats())
        out.append((r, stats))
        if progress is not None:
            _report(progress, r, stats)
    env.close()
    return out


def summarize_benchmark(results: list[EpisodeResult], stats: list[dict]) -> dict:
    """`rollout.summarize` plus decision counts, planner latency and agent stats.

    Args:
        results: One `EpisodeResult` per episode.
        stats: One `agent.episode_stats()` dict per episode.

    Returns:
        Summary dict. `mean_decisions*` and `mean_planner_latency_ms` are only
        present for agents that report `decisions` (hierarchical ones).
    """
    summary = summarize(results)
    keys = sorted({k for s in stats for k in s})
    for k in keys:
        values = [s[k] for s in stats if k in s]
        summary[f"mean_{k}"] = float(np.mean(values))
    if "decisions" in keys:
        ok = [s["decisions"] for r, s in zip(results, stats) if r.success]
        summary["mean_decisions_to_success"] = float(np.mean(ok)) if ok else None
        total = sum(s["decisions"] for s in stats)
        planner_time = sum(s.get("planner_time_s", 0.0) for s in stats)
        summary["mean_planner_latency_ms"] = 1e3 * planner_time / total if total else None
    return summary


def run_benchmark(
    make_agent: AgentFactory,
    name: str,
    split: str | Split = "dev",
    physics: str = "contained",
    obs_type: str = "state",
    metadata: dict | None = None,
    processes: int = 1,
    out_dir: Path | str | None = RESULTS_DIR,
    progress: bool = False,
) -> dict:
    """Runs an agent on a benchmark split and writes the result file.

    Args:
        make_agent: Builds a fresh agent for a given env. Must be picklable
            (a module-level function or `functools.partial`) if `processes > 1`.
        name: Short run name for the results table, e.g. "llm-haiku-fewshot".
        split: A key of `SPLITS` (not "train"), or a custom `Split` for tests.
        physics: A key of `PHYSICS`.
        obs_type: Observation type passed to the env.
        metadata: Extra fields to record, e.g. `{"model": "...", "prompt": "v3"}`.
        processes: Worker processes; episodes are split between them. Each
            process builds its own agent, so this also parallelises API calls.
        out_dir: Folder for the JSON result file; None to skip writing.
        progress: Print a line after every episode (outcome, running success
            rate, elapsed time and an estimate of the time left).

    Returns:
        The full result record (also written to `out_dir`).

    Raises:
        ValueError: For the train split or an unknown split / physics.
    """
    if isinstance(split, str):
        if split == "train":
            raise ValueError("the train split is for training, not scoring; use dev or test")
        split = SPLITS[split]
    if physics not in PHYSICS:
        raise ValueError(f"physics must be one of {list(PHYSICS)}, got {physics!r}")

    seeds = list(split.seeds)
    t0 = time.perf_counter()
    if progress:
        print(f"{name}: {len(seeds)} episodes on {max(processes, 1)} process(es)", flush=True)
    if processes <= 1:
        tracker = None
        if progress:
            tracker = (
                _LocalCounter(),
                _LocalCounter(),
                contextlib.nullcontext(),
                len(seeds),
                time.time(),
            )
        chunks = [_run_seeds(make_agent, physics, obs_type, seeds, tracker)]
    else:
        parts = [seeds[i::processes] for i in range(processes)]
        ctx = mp.get_context("spawn")
        with contextlib.ExitStack() as stack:
            tracker = None
            if progress:
                manager = stack.enter_context(ctx.Manager())
                tracker = (manager.Value("i", 0), manager.Value("i", 0), manager.Lock(),
                           len(seeds), time.time())  # fmt: skip
            job = functools.partial(_run_seeds, make_agent, physics, obs_type, progress=tracker)
            with ctx.Pool(processes) as pool:
                chunks = pool.map(job, parts)
    pairs = sorted((p for c in chunks for p in c), key=lambda p: p[0].seed)
    results, stats = [r for r, _ in pairs], [s for _, s in pairs]

    record = {
        "name": name,
        "benchmark_version": VERSION,
        "split": split.name,
        "first_seed": split.first_seed,
        "episodes": split.episodes,
        "physics": physics,
        "env": asdict(PHYSICS[physics]),
        "obs_type": obs_type,
        "commands_version": commands.VERSION,
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "metadata": metadata or {},
        "summary": summarize_benchmark(results, stats),
        "per_episode": [{**r.metrics(), **s} for r, s in zip(results, stats)],
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}__{split.name}__{physics}.json"
        path.write_text(json.dumps(record, indent=2))
        record["path"] = str(path)
    return record


def load_results(results_dir: Path | str = RESULTS_DIR) -> list[dict]:
    """Loads every result file in a folder, sorted by split, physics and name."""
    records = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*.json"))]
    return sorted(records, key=lambda r: (r["split"], r["physics"], r["name"]))


def _cell(value, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def results_table(records: list[dict]) -> str:
    """Formats result records as one markdown table."""
    header = (
        "| name | split | physics | n | success | max cov | steps to success | "
        "decisions to success | planner ms | commit |"
    )
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        s = r["summary"]
        commit = (r.get("git_commit") or "?") + ("*" if r.get("git_dirty") else "")
        lines.append(
            f"| {r['name']} | {r['split']} | {r['physics']} | {r['episodes']} "
            f"| {s['success_rate']:.1%} | {s['mean_max_coverage']:.3f} "
            f"| {_cell(s['mean_steps_to_success'], '.0f')} "
            f"| {_cell(s.get('mean_decisions_to_success'), '.1f')} "
            f"| {_cell(s.get('mean_planner_latency_ms'), '.2f')} | {commit} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """`python -m cs5446_project.benchmark table [results_dir]`: prints the results table."""
    p = argparse.ArgumentParser(description="Benchmark utilities.")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table", help="print a markdown table of all results")
    t.add_argument("results_dir", nargs="?", default=str(RESULTS_DIR))
    args = p.parse_args(argv)
    if args.cmd == "table":
        records = load_results(args.results_dir)
        if not records:
            print(f"no results in {args.results_dir}/")
            return
        print(results_table(records))
        print("\n* = run from uncommitted changes")


if __name__ == "__main__":
    main()
