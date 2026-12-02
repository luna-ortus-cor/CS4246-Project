"""Trains the macro-command hierarchy: one worker, then a PPO planner over the 26 commands.

1. Worker: PPO on `WorkerEnv` (`worker_env.py`) for `--worker-steps` env
   steps: one goal-conditioned network for every command of the frozen
   interface (`commands.py`, commands-v1).
2. Planner: PPO with a categorical policy over the 26 commands on
   `PlannerEnv` (`planner_env.py`), with the frozen worker executing them,
   until `--planner-env-steps` env steps have been simulated.
3. Evaluate the full agent (`--agent hierarchical --planner neural --worker
   neural`) on the comparison episodes, deterministic and sampled.

Writes to `<checkpoint-dir>/<run-name>/` (git-ignored):
    worker/, planner/          each phase's run (config.json, progress.csv,
                               ckpt_<N>_steps.zip, resume.json,
                               final_model.zip; the planner also env_steps.txt)
    phases.csv, eval.csv, episodes.csv   see `train_common.py`

An interrupted run continues from its newest checkpoint when the same
command is run again (see `train_common.py`).

Example:
    uv run cs5446-train-macro --run-name macro-v1-s0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cs5446_project.agents.neural_worker import DEFAULT_CHECKPOINT
from cs5446_project.train_common import (
    NET_ARCH,
    hierarchy_parser,
    train_hierarchy,
    train_planner_phase,
    train_worker_phase,
)

# The macro planner's PPO settings from the earlier runs; the entropy bonus
# keeps the categorical policy trying other commands.
PLANNER_PPO = {
    "learning_rate": 3e-4,
    "batch_size": 512,
    "n_epochs": 10,
    "gamma": 0.99,
    "ent_coef": 0.01,
    "policy_kwargs": {"net_arch": NET_ARCH},
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.

    Returns:
        The parsed arguments.
    """
    p = hierarchy_parser("Train the macro-command hierarchy (commands-v1).", DEFAULT_CHECKPOINT)
    return p.parse_args(argv)


def build_agent(env, deterministic: bool, run_dir: Path):
    """The trained hierarchy: neural planner and worker from `run_dir`."""
    from cs5446_project import registry

    kwargs = {"checkpoint": run_dir, "deterministic": deterministic}
    return registry.build_agent(
        env,
        agent="hierarchical",
        planner="neural",
        worker="neural",
        planner_kwargs=kwargs,
        worker_kwargs=kwargs,
    )


def train(args: argparse.Namespace) -> Path:
    """Runs both phases and the evaluation.

    Args:
        args: Parsed arguments from `parse_args`.

    Returns:
        The run directory.
    """
    from cs5446_project.planner_env import PlannerEnv
    from cs5446_project.train_callbacks import CommandStatsCallback
    from cs5446_project.worker_env import WorkerEnv

    def worker_phase(out: Path) -> tuple[int, float]:
        return train_worker_phase(
            out, args, WorkerEnv, {"frame": args.worker_frame}, [CommandStatsCallback()]
        )

    def planner_phase(out: Path, worker: Path) -> tuple[int, float]:
        env_kwargs = {
            "worker": "neural",
            "worker_kwargs": {"checkpoint": str(worker)},
            "max_episode_steps": args.max_episode_steps,
        }
        return train_planner_phase(out, args, PlannerEnv, env_kwargs, PLANNER_PPO, [])

    return train_hierarchy(args, worker_phase, planner_phase, build_agent)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.
    """
    train(parse_args(argv))


if __name__ == "__main__":
    main()
