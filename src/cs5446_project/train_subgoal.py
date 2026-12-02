"""Trains the continuous-subgoal hierarchy (`subgoal_env.py`): worker, then planner.

1. Worker: PPO on `SubgoalWorkerEnv` for `--worker-steps` env steps, with the
   same PPO settings as the macro-command worker.
2. Planner: PPO with a Gaussian policy over target poses on
   `SubgoalPlannerEnv`, over the frozen worker, until `--planner-env-steps`
   env steps have been simulated.
3. Evaluate the full agent (`--agent subgoal_hier`) on the comparison
   episodes, deterministic and sampled.

Planner, reward and schedule are the E8 configuration of the experiment log
(93.6% mean success over five seeds at this budget); the worker has the
shared worker-v3 inputs and action (`subgoal_env.py`).

Writes to `<checkpoint-dir>/<run-name>/` (git-ignored):
    worker/, planner/          each phase's run (config.json, progress.csv,
                               ckpt_<N>_steps.zip, resume.json,
                               final_model.zip; the planner also env_steps.txt)
    phases.csv, eval.csv, episodes.csv   see `train_common.py`

An interrupted run continues from its newest checkpoint when the same
command is run again (see `train_common.py`).

Example:
    uv run cs5446-train-subgoal --run-name subgoal-s0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cs5446_project.agents.subgoal_hier import DEFAULT_CHECKPOINT
from cs5446_project.train_common import (
    NET_ARCH,
    hierarchy_parser,
    train_hierarchy,
    train_planner_phase,
    train_worker_phase,
)

# A Gaussian over target poses, starting fairly narrow (std ~0.6 of the
# target range) and allowed to sharpen to 0.05; no entropy bonus.
PLANNER_PPO = {
    "learning_rate": 3e-4,
    "batch_size": 512,
    "n_epochs": 10,
    "gamma": 0.99,
    "ent_coef": 0.0,
    "policy_kwargs": {"net_arch": NET_ARCH, "log_std_init": -0.5},
}
PLANNER_MIN_STD = 0.05


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.

    Returns:
        The parsed arguments.
    """
    p = hierarchy_parser("Train the continuous-subgoal hierarchy.", DEFAULT_CHECKPOINT)
    return p.parse_args(argv)


def build_agent(env, deterministic: bool, run_dir: Path):
    """The trained hierarchy from `run_dir`."""
    from cs5446_project import registry

    return registry.build_agent(
        env,
        agent="subgoal_hier",
        agent_kwargs={"checkpoint": run_dir, "deterministic": deterministic},
    )


def train(args: argparse.Namespace) -> Path:
    """Runs both phases and the evaluation.

    Args:
        args: Parsed arguments from `parse_args`.

    Returns:
        The run directory.
    """
    from cs5446_project.subgoal_env import SubgoalPlannerEnv, SubgoalWorkerEnv
    from cs5446_project.train_callbacks import MinStdCallback

    def worker_phase(out: Path) -> tuple[int, float]:
        return train_worker_phase(out, args, SubgoalWorkerEnv, {"frame": args.worker_frame}, [])

    def planner_phase(out: Path, worker: Path) -> tuple[int, float]:
        env_kwargs = {"worker_checkpoint": str(worker), "max_episode_steps": args.max_episode_steps}
        return train_planner_phase(
            out, args, SubgoalPlannerEnv, env_kwargs, PLANNER_PPO, [MinStdCallback(PLANNER_MIN_STD)]
        )

    return train_hierarchy(args, worker_phase, planner_phase, build_agent)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.
    """
    train(parse_args(argv))


if __name__ == "__main__":
    main()
