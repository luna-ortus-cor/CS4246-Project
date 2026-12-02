"""Command-line entry point: run and evaluate any registered agent on Push-T.

Episode and environment settings live in `config.py`; the CLI only selects the
algorithm and outputs.

Run `uv run cs5446-project --help` for examples, including each of the five trained
setups in `models/`.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
from pathlib import Path

from cs5446_project import benchmark, config, registry
from cs5446_project.commands import STEPS_PER_COMMAND
from cs5446_project.env import make_env
from cs5446_project.rollout import evaluate

EXAMPLES = """examples:
  uv run cs5446-project --agent random
  uv run cs5446-project --agent hierarchical --planner random --worker random --render
  uv run cs5446-project --agent hierarchical --planner greedy --worker scripted --benchmark dev
  uv run cs5446-project --video-dir videos --save-trajectories data/random.pkl

the five trained setups in models/ (seed 0 shown; s1 to s4 load the same way):
  # macro-command hierarchy, T-frame worker
  uv run cs5446-project --agent hierarchical --planner neural --worker neural \\
      --planner-checkpoint models/macro/macro-v2-s0-ext \\
      --worker-checkpoint models/macro/macro-v2-s0-ext
  # macro-command hierarchy, world-frame worker
  uv run cs5446-project --agent hierarchical --planner neural --worker neural \\
      --planner-checkpoint models/macro/macro-v3-s0-ext \\
      --worker-checkpoint models/macro/macro-v3-s0-ext
  # continuous-subgoal hierarchy, T-frame and world-frame worker
  uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext
  uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v3-s0-ext
  # flat network
  uv run cs5446-project --agent neural_flat --checkpoint models/flat/flat-v4-s0-ext/final_model.zip
  # add --stochastic for sampled actions, or --benchmark test --name NAME to score on the test split
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.

    Returns:
        The parsed arguments.
    """
    from cs5446_project import agents  # noqa: F401  (populates the registries)

    p = argparse.ArgumentParser(
        description="Run an agent on Push-T.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--agent", default="random", choices=sorted(registry.AGENTS))
    p.add_argument(
        "--planner",
        default="random",
        choices=sorted(registry.PLANNERS),
        help="used when --agent hierarchical",
    )
    p.add_argument(
        "--worker",
        default="random",
        choices=sorted(registry.WORKERS),
        help="used when --agent hierarchical",
    )
    p.add_argument(
        "--steps-per-command",
        type=int,
        default=STEPS_PER_COMMAND,
        help="max env steps per macro-command (hierarchical only; frozen spec: 30)",
    )
    p.add_argument(
        "--planner-checkpoint",
        type=Path,
        default=None,
        help="model file, run dir or dir of runs for --planner neural "
        "(default: newest run under checkpoints/macro); planner model for --agent subgoal_hier",
    )
    p.add_argument(
        "--worker-checkpoint",
        type=Path,
        default=None,
        help="model file, run dir or dir of runs for --worker neural "
        "(default: newest run under checkpoints/macro); worker model for --agent subgoal_hier",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="model file, run dir or dir of runs for --agent neural_flat (default: newest under "
        "checkpoints/flat) or --agent subgoal_hier (default: newest under checkpoints/subgoal); "
        "RL checkpoint for --agent hrl or --worker td3 (see `python -m cs5446_project.rl`)",
    )
    p.add_argument(
        "--stochastic",
        action="store_true",
        help="sample the learned policies' actions instead of taking their means",
    )
    p.add_argument(
        "--episodes", type=int, default=None, help=f"default: config.EPISODES ({config.EPISODES})"
    )
    p.add_argument(
        "--seed", type=int, default=None, help=f"first episode's seed (default: {config.SEED})"
    )
    p.add_argument("--render", action="store_true", help="show a live pygame window")
    p.add_argument(
        "--fps",
        type=float,
        default=100,
        help="playback speed for --render and GIFs in env steps/s (default: CONTROL_HZ = real time)",
    )
    p.add_argument("--video-dir", type=Path, default=None, help="save one GIF per episode")
    p.add_argument(
        "--save-trajectories",
        type=Path,
        default=None,
        help="pickle per-step transitions (obs, action, poses, command, ...)",
    )
    b = p.add_argument_group(
        "benchmark", "score on a fixed seed split with fixed settings (see benchmark.py)"
    )
    b.add_argument(
        "--benchmark",
        choices=[s for s in benchmark.SPLITS if s != "train"],
        help="split to run; ignores EPISODES, SEED and the env settings in config.py",
    )
    b.add_argument("--physics", choices=list(benchmark.PHYSICS), default="contained")
    b.add_argument("--name", help="run name in the results table (default: from the agent)")
    b.add_argument("--processes", type=int, default=1, help="parallel worker processes")
    b.add_argument(
        "--progress", action="store_true", help="print a line after every benchmark episode"
    )
    b.add_argument(
        "--results-dir", type=Path, default=benchmark.RESULTS_DIR, help="where to write results"
    )
    b.add_argument(
        "--meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra metadata to record, e.g. --meta model=claude-haiku (repeatable)",
    )
    args = p.parse_args(argv)
    if args.benchmark and (args.render or args.video_dir or args.save_trajectories):
        p.error("--benchmark can't be combined with --render, --video-dir or --save-trajectories")
    bad = [m for m in args.meta if "=" not in m]
    if bad:
        p.error(f"--meta expects KEY=VALUE, got {bad}")
    return args


def _agent_args(args: argparse.Namespace, control_hz: int) -> dict:
    """Returns the `registry.build_agent` arguments the command line asks for.

    Args:
        args: Parsed arguments.
        control_hz: Actions per second of the env the agent will run on.

    Returns:
        Keyword arguments for `registry.build_agent`, without the env.
    """

    def learned(checkpoint: Path | None, **kwargs) -> dict:
        # An unset checkpoint falls back to the class's default location.
        kwargs["deterministic"] = not args.stochastic
        if checkpoint is not None:
            kwargs["checkpoint"] = checkpoint
        return kwargs

    agent_kwargs, planner_kwargs, worker_kwargs = {}, {}, {}
    if args.agent == "hierarchical":
        agent_kwargs = {"max_steps_per_command": args.steps_per_command, "control_hz": control_hz}
        if args.planner == "neural":
            planner_kwargs = learned(args.planner_checkpoint)
        if args.worker == "neural":
            worker_kwargs = learned(args.worker_checkpoint)
        elif args.worker == "td3" and args.checkpoint is not None:
            worker_kwargs = {"checkpoint": str(args.checkpoint)}
    elif args.agent == "hrl":
        if args.checkpoint is not None:
            agent_kwargs = {"checkpoint": str(args.checkpoint)}
    elif args.agent == "neural_flat":
        agent_kwargs = learned(args.checkpoint)
    elif args.agent == "subgoal_hier":
        agent_kwargs = learned(
            args.checkpoint,
            planner_checkpoint=args.planner_checkpoint,
            worker_checkpoint=args.worker_checkpoint,
        )
    return {
        "agent": args.agent,
        "planner": args.planner,
        "worker": args.worker,
        "agent_kwargs": agent_kwargs,
        "planner_kwargs": planner_kwargs,
        "worker_kwargs": worker_kwargs,
    }


def _run_name(args: argparse.Namespace) -> str:
    if args.name:
        return args.name
    if args.agent == "hierarchical":
        return f"hierarchical-{args.planner}-{args.worker}"
    return args.agent


def run_benchmark_cli(args: argparse.Namespace) -> None:
    """Runs `--benchmark` and prints the summary and result path."""
    make_agent = functools.partial(
        registry.build_agent, **_agent_args(args, benchmark.PHYSICS[args.physics].control_hz)
    )
    checkpoints = {
        "checkpoint": args.checkpoint,
        "planner_checkpoint": args.planner_checkpoint,
        "worker_checkpoint": args.worker_checkpoint,
    }
    metadata = {
        "agent": args.agent,
        **(
            {"planner": args.planner, "worker": args.worker} if args.agent == "hierarchical" else {}
        ),
        **({"steps_per_command": args.steps_per_command} if args.agent == "hierarchical" else {}),
        **{k: str(v) for k, v in checkpoints.items() if v is not None},
        **({"stochastic": True} if args.stochastic else {}),
        **dict(m.split("=", 1) for m in args.meta),
    }
    record = benchmark.run_benchmark(
        make_agent,
        name=_run_name(args),
        split=args.benchmark,
        physics=args.physics,
        obs_type=config.OBS_TYPE,
        metadata=metadata,
        processes=args.processes,
        out_dir=args.results_dir,
        progress=args.progress,
    )
    print(json.dumps(record["summary"], indent=2))
    print(f"saved {record['path']}")


def main(argv: list[str] | None = None) -> None:
    """Builds the env and agent, runs the evaluation and saves any outputs.

    Args:
        argv: Argument list; defaults to `sys.argv[1:]`.
    """
    args = parse_args(argv)
    if args.benchmark:
        run_benchmark_cli(args)
        return

    env = make_env(
        obs_type=config.OBS_TYPE,
        render_mode="human" if args.render else "rgb_array",
        max_episode_steps=config.MAX_EPISODE_STEPS,
        control_hz=config.CONTROL_HZ,
        contain_block=config.CONTAIN_BLOCK,
        random_goal=config.RANDOM_GOAL,
        image_size=config.IMAGE_SIZE,
    )

    agent = registry.build_agent(env, **_agent_args(args, config.CONTROL_HZ))

    summary, results = evaluate(
        env,
        agent,
        n_episodes=args.episodes or config.EPISODES,
        seed=config.SEED if args.seed is None else args.seed,
        record_transitions=args.save_trajectories is not None,
        record_frames=args.video_dir is not None and not args.render,
        render_fps=args.fps,
    )
    env.close()

    for r in results:
        print(
            f"seed={r.seed:<4} success={r.success!s:<5} steps={r.steps:<4} "
            f"max_cov={r.max_coverage:.2f} final_cov={r.final_coverage:.2f} "
            f"pos_err={r.final_pos_error:.1f}px"
        )
    print(json.dumps(summary, indent=2))

    if args.video_dir is not None and not args.render:
        import imageio.v3 as iio

        args.video_dir.mkdir(parents=True, exist_ok=True)
        fps = args.fps or env.metadata["render_fps"]
        for r in results:
            path = args.video_dir / f"{args.agent}_seed{r.seed}.gif"
            iio.imwrite(path, r.frames, duration=1000 / fps, loop=0)
        print(f"saved {len(results)} GIFs to {args.video_dir}/")

    if args.save_trajectories is not None:
        args.save_trajectories.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_trajectories, "wb") as f:
            pickle.dump(
                [{"metrics": r.metrics(), "transitions": r.transitions} for r in results], f
            )
        print(f"saved trajectories to {args.save_trajectories}")


if __name__ == "__main__":
    main()
