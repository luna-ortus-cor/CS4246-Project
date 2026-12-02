"""Trains the flat (single-network) PPO baseline on `FlatEnv`.

One policy drives the pusher for whole Push-T episodes, with the planner's
task reward plus the worker's approach shaping (see `flat_env.py`). PPO
settings match the workers' (`train_common.WORKER_PPO`) except the discount,
so the comparison with the hierarchies differs only in structure. The
default budget is theirs, 46.4M env steps. At the end the final model is
evaluated on the comparison episodes, as for the hierarchies.

Each run writes to `<checkpoint-dir>/<run-name>/` (git-ignored):
    config.json, progress.csv  arguments, task settings and the PPO log
    ckpt_<N>_steps.zip         periodic checkpoints, to evaluate any budget
    resume.json                the newest checkpoint, for resuming
    best_model.zip             best periodic eval (monitoring only; noisy)
    final_model.zip            weights at the end
    phases.csv, eval.csv, episodes.csv   see `train_common.py`

An interrupted run continues from its newest checkpoint when the same
command is run again, and a finished one can be given more steps with
`--extend-from` (see `train_common.py`).

Example:
    uv run cs5446-train-flat --run-name flat-s0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cs5446_project.agents.neural_flat import DEFAULT_CHECKPOINT
from cs5446_project.flat_env import FlatEnv
from cs5446_project.planner_env import GOAL_REWARD, SHAPING, TIME_PENALTY, TIMEOUT_REWARD
from cs5446_project.train_common import (
    EVAL_EPISODES,
    EVAL_SEED,
    MIN_STD,
    WORKER_PPO,
    PhaseLog,
    component_seed,
    extend_run,
    final_evaluation,
    learn_resumable,
    ppo,
    run_dir_for,
    save_config,
    vec_env,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.

    Returns:
        The parsed arguments.
    """
    p = argparse.ArgumentParser(description="Train the flat PPO Push-T baseline.")
    p.add_argument("--timesteps", type=int, default=46_421_760, help="total env steps")
    p.add_argument("--n-envs", type=int, default=8, help="parallel training envs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--run-name", default=None, help="default: a timestamp")
    p.add_argument(
        "--extend-from", type=Path, default=None, help="finished run to continue under --run-name"
    )
    p.add_argument("--checkpoint-freq", type=int, default=1_000_000, help="env steps between saves")
    p.add_argument("--eval-freq", type=int, default=1_000_000, help="env steps between evals")
    p.add_argument("--eval-episodes", type=int, default=20, help="per periodic eval")
    p.add_argument(
        "--final-eval-episodes", type=int, default=EVAL_EPISODES, help="comparison episodes"
    )
    p.add_argument("--eval-seed", type=int, default=EVAL_SEED, help="first comparison seed")
    p.add_argument("--max-episode-steps", type=int, default=600)
    p.add_argument("--random-goal", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--near-start-prob", type=float, default=0.75)
    p.add_argument("--wall-start-prob", type=float, default=0.25)
    p.add_argument("--goal-reward", type=float, default=GOAL_REWARD)
    p.add_argument("--timeout-reward", type=float, default=TIMEOUT_REWARD)
    p.add_argument("--time-penalty", type=float, default=TIME_PENALTY, help="per env step")
    p.add_argument("--shaping", type=float, default=SHAPING)
    p.add_argument("--approach", type=float, default=0.5, help="pusher-to-T approach weight")
    p.add_argument(
        "--gamma",
        type=float,
        default=0.999,
        help="per env step (a planner decision spans ~30 steps, so 0.99 per decision "
        "is about 0.9997 per step)",
    )
    p.add_argument("--min-std", type=float, default=MIN_STD, help="action noise floor; 0 disables")
    p.add_argument(
        "--subproc", action=argparse.BooleanOptionalAction, default=True, help="one process per env"
    )
    return p.parse_args(argv)


def train(args: argparse.Namespace) -> Path:
    """Runs PPO training and the evaluation, resuming an interrupted run.

    Args:
        args: Parsed arguments from `parse_args`.

    Returns:
        The run directory.
    """
    from cs5446_project import registry

    run_dir = run_dir_for(args)
    env_kwargs = {
        "max_episode_steps": args.max_episode_steps,
        "random_goal": args.random_goal,
        "near_start_prob": args.near_start_prob,
        "wall_start_prob": args.wall_start_prob,
        "reward": {
            "goal": args.goal_reward,
            "timeout": args.timeout_reward,
            "time": args.time_penalty,
            "shaping": args.shaping,
            "approach": args.approach,
        },
    }
    probe = FlatEnv(**env_kwargs)
    save_config(run_dir, args, probe.config())
    probe.close()
    if args.extend_from:
        extend_run(args.extend_from, run_dir, args, {"flat": Path()})

    log = PhaseLog(run_dir / "phases.csv")
    if "flat" not in log.done:
        log.add("flat", *_train_flat(args, run_dir, env_kwargs))
    if (run_dir / "eval.csv").is_file():
        print(f"{run_dir} is already trained and evaluated", flush=True)
        return run_dir
    final_evaluation(
        run_dir,
        lambda env, d: registry.build_agent(
            env,
            agent="neural_flat",
            agent_kwargs={"checkpoint": run_dir / "final_model.zip", "deterministic": d},
        ),
        args.final_eval_episodes,
        args.eval_seed,
        args.max_episode_steps,
        log.steps,
        log.wall,
    )
    return run_dir


def _train_flat(args: argparse.Namespace, run_dir: Path, env_kwargs: dict) -> tuple[int, float]:
    """The training phase; returns `(env steps, wall seconds)`."""
    from cs5446_project.train_callbacks import (
        EpisodeInfoCallback,
        MinStdCallback,
        SuccessEvalCallback,
    )

    seed = component_seed(args.seed)
    env = vec_env(FlatEnv, args.n_envs, seed, env_kwargs, subproc=args.subproc)
    eval_env = vec_env(FlatEnv, 1, seed + 10_000, env_kwargs)
    callbacks = [
        EpisodeInfoCallback(("max_coverage", "elapsed_steps")),
        SuccessEvalCallback(
            eval_env,
            n_eval_episodes=args.eval_episodes,
            eval_freq=max(args.eval_freq // args.n_envs, 1),
            best_path=run_dir / "best_model.zip",
            log_path=str(run_dir),
            deterministic=True,
            verbose=1,
        ),
    ]
    if args.min_std > 0:
        callbacks.append(MinStdCallback(args.min_std))
    try:
        model, wall = learn_resumable(
            run_dir,
            env,
            lambda e: ppo(e, seed, **{**WORKER_PPO, "gamma": args.gamma}),
            callbacks,
            args.checkpoint_freq,
            timesteps=args.timesteps,
        )
    finally:
        env.close()
        eval_env.close()
    return int(model.num_timesteps), wall


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.
    """
    train(parse_args(argv))


if __name__ == "__main__":
    main()
