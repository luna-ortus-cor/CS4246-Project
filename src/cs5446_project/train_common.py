"""Pieces shared by the three training scripts (`train_macro`, `train_subgoal`, `train_flat`).

Every method is trained and scored under the same contract as in the
experiment log: the same task reward, every env step simulated for training
counted against the budget (worker phases included), the same PPO settings
for every network that acts each env step, and the same evaluation: 200
random-goal episodes from seed 3000, once with deterministic actions and
once with sampled ones (sampling helped every method, flat the most, so
both are reported).

Each run writes `phases.csv` (env steps and wall time per phase), `eval.csv`
(one row per action mode) and `episodes.csv` (every evaluated episode, for
paired tests between methods).

Runs resume: every phase saves `ckpt_<N>_steps.zip` and a `resume.json`
periodically and when it is interrupted (Ctrl+C or SIGTERM, which a reboot
sends). Running the same command again skips finished phases (those in
`phases.csv`), continues an interrupted one from its newest checkpoint, and
skips the evaluation if `eval.csv` exists. The arguments must match the
run's `config.json`. Each resumed attempt keeps its earlier PPO log as
`progress.until_<N>.csv` (`read_progress` joins them). A resumed run is not
bit-identical to an uninterrupted one: the training envs restart their
episodes and random streams at the resume point.

Finished runs extend: `--extend-from <run>` continues a finished run under a
new `--run-name` with a bigger budget, and leaves the finished run as it was.
Its final models and PPO logs are copied, then each phase resumes as above: a
hierarchy's worker trains on first, then its planner over the extended
worker. Budgets are totals, so `--worker-steps=48000000` extends a 24M worker
by 24M. Settings that shape training must match the finished run.

Seeds: a run's `--seed` sets everything it draws at random, through
`component_seed`: the networks' initialisation and the training envs' start
states, goals and commands. Seeds are spaced so that no two runs share a
training env's seed.

Attributes:
    EVAL_SEED, EVAL_EPISODES: The comparison episodes.
    EXTENSION_FREE_ARGS: Arguments an extended run may change: where it goes,
        its budget, how often it saves and how often it is tested.
    NET_ARCH: Actor and critic layers of every network.
    WORKER_PPO: PPO settings for the networks that act every env step
        (both hierarchies' workers and the flat agent; flat overrides gamma).
    MIN_STD: Floor on the action noise of those networks.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import time
from collections.abc import Callable
from pathlib import Path

from cs5446_project.worker_env import DEFAULT_FRAME, WORKER_VERSIONS

EVAL_SEED = 3000
EVAL_EPISODES = 200
NET_ARCH = {"pi": [256, 256], "vf": [256, 256]}
WORKER_PPO = {
    "learning_rate": 3e-4,
    "n_steps": 1024,
    "batch_size": 2048,
    "n_epochs": 10,
    "gamma": 0.99,
    "ent_coef": 0.0,
    "policy_kwargs": {"net_arch": NET_ARCH, "log_std_init": -1.0},
}
MIN_STD = 0.1
EXTENSION_FREE_ARGS = {
    "extend_from", "run_name", "checkpoint_dir", "subproc",
    "worker_steps", "planner_env_steps", "timesteps",
    "worker_checkpoint_freq", "planner_checkpoint_freq", "checkpoint_freq",
    "eval_freq", "eval_episodes", "final_eval_episodes",
}  # fmt: skip


def component_seed(seed: int, offset: int = 0) -> int:
    """The seed of one component of run `seed`: `1000 * seed + offset`.

    Offsets: flat 0, a hierarchy's worker 1 and planner 2. SB3 seeds the
    `i`-th training env with this plus `i`, so runs never share an env seed
    (with at most 1000 envs). Seed 0 gives the seeds used before this spacing.
    """
    return 1000 * seed + offset


def ppo(env, seed: int, **kwargs):
    """A fresh SB3 PPO model with the settings every run shares.

    Args:
        env: The (vectorised) training env.
        seed: Seed for the model's RNGs.
        **kwargs: Remaining PPO arguments (`WORKER_PPO` or a planner's).
    """
    from stable_baselines3 import PPO

    return PPO("MlpPolicy", env, gae_lambda=0.95, clip_range=0.2, seed=seed, device="cpu",
               verbose=1, **kwargs)  # fmt: skip


def vec_env(env_cls, n_envs: int, seed: int, env_kwargs: dict, subproc: bool = True):
    """`n_envs` copies of `env_cls`, one process each unless `subproc` is off."""
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    vec_cls = SubprocVecEnv if subproc and n_envs > 1 else DummyVecEnv
    return make_vec_env(env_cls, n_envs=n_envs, seed=seed, env_kwargs=env_kwargs,
                        vec_env_cls=vec_cls)  # fmt: skip


def save_config(out: Path, args: argparse.Namespace | dict, task: dict | None = None) -> None:
    """Writes `config.json` with the run's arguments and, if given, its task settings.

    Raises:
        ValueError: If `out` already holds a run started with other arguments,
            so a resumed run can't silently change seed or settings.
    """
    out.mkdir(parents=True, exist_ok=True)
    args = json.loads(json.dumps(args if isinstance(args, dict) else vars(args), default=str))
    path = out / "config.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        old = saved.get("args", saved)  # phase configs nest the args; run configs don't
        diff = {k: (old.get(k), v) for k, v in args.items() if old.get(k) != v}
        if diff:
            raise ValueError(
                f"{out} was started with other arguments ({diff}, as (saved, now)); "
                "resume with the same arguments or use another --run-name"
            )
    config = args if task is None else {"args": args, "task": task}
    path.write_text(json.dumps(config, indent=2))


def run_dir_for(args: argparse.Namespace) -> Path:
    """`<checkpoint-dir>/<run-name>`, the name defaulting to a timestamp."""
    return args.checkpoint_dir / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))


class PhaseLog:
    """Appends one row per finished training phase to `phases.csv`, with running totals.

    An existing file (a resumed run) is kept: its phases count as done.

    Args:
        path: The CSV file to write.

    Attributes:
        done: Names of the phases already finished.
    """

    def __init__(self, path: Path):
        self.path = path
        self.steps = 0
        self.wall = 0.0
        self.done: set[str] = set()
        if path.is_file():
            for row in csv.DictReader(open(path)):
                self.done.add(row["phase"])
                self.steps, self.wall = int(row["cum_env_steps"]), float(row["cum_wall_s"])
            return
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(["phase", "env_steps", "cum_env_steps", "wall_s", "cum_wall_s"])

    def add(self, phase: str, steps: int, wall: float) -> None:
        """Records a finished phase of `steps` env steps that took `wall` seconds."""
        self.done.add(phase)
        self.steps += steps
        self.wall += wall
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([phase, steps, self.steps, round(wall, 1), round(self.wall, 1)])
        print(f"{phase}: {steps} env steps, {wall / 60:.1f} min (total {self.steps})", flush=True)


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _end_subprocesses(env) -> None:
    """Ends `env`'s processes after an interrupted `learn`.

    An interruption can land after some envs have answered the current step
    and before others have. `SubprocVecEnv.close` then waits for an answer from
    every env, including those already read, and never returns. The step's
    results are not needed, as the rollout is discarded.
    """
    from stable_baselines3.common.vec_env import SubprocVecEnv

    if isinstance(env, SubprocVecEnv):
        for process in env.processes:
            process.terminate()
        for process in env.processes:
            process.join()
        env.closed = True


def learn_resumable(
    out: Path,
    env,
    new_model: Callable,
    callbacks: list,
    save_every: int,
    timesteps: int | None = None,
    env_steps=None,
):
    """Runs `model.learn` for one phase, continuing from `out/resume.json` if there is one.

    Args:
        out: The phase's run directory.
        env: The vectorised training env.
        new_model: Builds a fresh model on `env` (used when not resuming).
        callbacks: Callbacks for `learn`.
        save_every: PPO timesteps between checkpoints (env steps; decisions
            for a planner).
        timesteps: Total PPO timesteps for the phase; None trains until a
            callback stops it (the planner's env-step budget).
        env_steps: The planner's `InfoSumCallback`, whose total is saved and
            restored with the checkpoints.

    Returns:
        `(model, wall seconds over every attempt)`. `final_model.zip` is saved
        only when the phase finishes; an interruption saves the state at the
        start of the current rollout and `resume.json` instead, ends `env`'s
        processes, then re-raises.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    from cs5446_project.train_callbacks import RESUME_FILE, ResumeCheckpointCallback

    state_file = out / RESUME_FILE
    state = json.loads(state_file.read_text()) if state_file.is_file() else None
    if state is None:
        model = new_model(env)
    else:
        model = PPO.load(out / state["model"], env=env, device="cpu")
        kept = out / f"progress.until_{state['num_timesteps']}.csv"
        if (out / "progress.csv").is_file() and not kept.is_file():  # stopped again: already kept
            (out / "progress.csv").rename(kept)
        if env_steps is not None:
            env_steps.total = int(state["env_steps"])
        print(f"resuming {out} from {state['model']}", flush=True)
    model.set_logger(configure(str(out), ["stdout", "csv"]))
    checkpoint = ResumeCheckpointCallback(
        out,
        save_every,
        wall_before=0.0 if state is None else float(state["wall_s"]),
        extra=None if env_steps is None else (lambda: {"env_steps": env_steps.total}),
    )
    total = 10**12 if timesteps is None else max(timesteps - model.num_timesteps, 0)
    finished = False
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        model.learn(
            total_timesteps=total,
            callback=[*callbacks, checkpoint],
            reset_num_timesteps=state is None,
        )
        finished = True
    finally:
        signal.signal(signal.SIGTERM, previous)
        if finished:
            model.save(out / "final_model.zip")
        else:
            if checkpoint.started:
                checkpoint.save()
                print(f"interrupted; resume point saved in {out}", flush=True)
            _end_subprocesses(env)
    return model, checkpoint.wall()


def extend_run(
    source: Path, run_dir: Path, args: argparse.Namespace, phases: dict[str, Path]
) -> None:
    """Sets up `run_dir` to continue the finished run `source`, which stays as it is.

    Each phase gets the source's final model as its newest checkpoint, its
    PPO logs and a `resume.json`, so `learn_resumable` carries on with the
    weights, optimizer state and step counts. Does nothing once `run_dir` has
    a `phases.csv`: an interrupted extension resumes like any other run.

    Args:
        source: The finished run's directory.
        run_dir: The new run's directory.
        args: The new run's arguments.
        phases: Each phase's name and its directory within a run.

    Raises:
        ValueError: If `source` is not finished or was trained with other
            settings, including a worker in another frame.
    """
    from stable_baselines3 import PPO

    from cs5446_project.train_callbacks import RESUME_FILE

    if (run_dir / "phases.csv").is_file():
        return
    if not (source / "eval.csv").is_file():
        raise ValueError(f"{source} is not a finished run: it has no eval.csv")
    saved = json.loads((source / "config.json").read_text())
    saved = saved.get("args", saved)
    now = json.loads(json.dumps(vars(args), default=str))
    diff = {
        k: (saved[k], v)
        for k, v in now.items()
        if k in saved and k not in EXTENSION_FREE_ARGS and saved[k] != v
    }
    if diff:
        raise ValueError(f"{source} was trained with other settings: {diff}, as (saved, now)")
    if "worker" in phases:
        worker = json.loads((source / phases["worker"] / "config.json").read_text())
        version = worker["task"]["worker_version"]
        if version != WORKER_VERSIONS[args.worker_frame]:
            raise ValueError(
                f"{source} has a {version} worker, not --worker-frame={args.worker_frame}"
            )
    walls = {r["phase"]: float(r["wall_s"]) for r in csv.DictReader(open(source / "phases.csv"))}
    for phase, sub in phases.items():
        out = run_dir / sub
        out.mkdir(parents=True, exist_ok=True)
        steps = PPO.load(source / sub / "final_model.zip", device="cpu").num_timesteps
        name = f"ckpt_{steps}_steps.zip"
        shutil.copy2(source / sub / "final_model.zip", out / name)
        for log in (source / sub).glob("progress*.csv"):
            shutil.copy2(log, out)
        state = {"model": name, "num_timesteps": steps, "wall_s": walls[phase]}
        if (source / sub / "env_steps.txt").is_file():
            state["env_steps"] = int((source / sub / "env_steps.txt").read_text())
        tmp = out / f"{RESUME_FILE}.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, out / RESUME_FILE)


def read_progress(run: Path) -> list[dict]:
    """A phase's PPO log, joining the parts of a resumed run.

    Each `progress.until_<N>.csv` contributes its rows up to step `N` (the
    rest were redone after resuming), followed by `progress.csv`.
    """
    parts = sorted(run.glob("progress.until_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
    rows = []
    for part in parts:
        until = int(part.stem.split("_")[-1])
        rows += [
            r
            for r in csv.DictReader(open(part))
            if not r.get("time/total_timesteps") or float(r["time/total_timesteps"]) <= until
        ]
    if (run / "progress.csv").is_file():
        rows += list(csv.DictReader(open(run / "progress.csv")))
    return rows


def evaluate_agent(build: Callable, episodes: int, seed: int, max_steps: int):
    """Runs an agent on the random-goal comparison episodes.

    Args:
        build: Function from an env to the agent.
        episodes: Episodes, with seeds `seed`, `seed + 1`, ...
        seed: First seed.
        max_steps: Episode time limit.

    Returns:
        `(summary, results)` from `rollout.evaluate`.
    """
    from cs5446_project.env import make_env
    from cs5446_project.rollout import evaluate

    env = make_env(
        obs_type="state", render_mode=None, max_episode_steps=max_steps, random_goal=True
    )
    summary, results = evaluate(env, build(env), n_episodes=episodes, seed=seed)
    env.close()
    return summary, results


def final_evaluation(
    run_dir: Path,
    build: Callable,
    episodes: int,
    seed: int,
    max_steps: int,
    env_steps: int,
    wall: float,
) -> list[dict]:
    """Evaluates a trained agent with deterministic and with sampled actions.

    Writes `eval.csv` and `episodes.csv` to `run_dir`.

    Args:
        run_dir: The run directory.
        build: Function from `(env, deterministic)` to the agent.
        episodes: Comparison episodes.
        seed: First comparison seed.
        max_steps: Episode time limit.
        env_steps: Training env steps used, for the log.
        wall: Training wall time (seconds), for the log.

    Returns:
        One summary row per action mode.
    """
    import torch

    rows, episode_rows = [], []
    for deterministic in (True, False):
        mode = "deterministic" if deterministic else "sampled"
        torch.manual_seed(seed)  # sampled actions come from torch's RNG
        summary, results = evaluate_agent(
            lambda env, d=deterministic: build(env, d), episodes, seed, max_steps
        )
        rows.append({"actions": mode, "env_steps": env_steps, "wall_s": round(wall, 1), **summary})
        episode_rows += [{"actions": mode, **r.metrics()} for r in results]
        print(
            f"eval ({mode}): success {summary['success_rate']:.3f}, task return "
            f"{summary['mean_task_return']:.2f}, steps to success "
            f"{summary['mean_steps_to_success']}",
            flush=True,
        )
    for name, table in (("eval.csv", rows), ("episodes.csv", episode_rows)):
        with open(run_dir / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return rows


def hierarchy_parser(description: str, checkpoint_dir: Path) -> argparse.ArgumentParser:
    """Arguments shared by the two hierarchies' training scripts.

    Defaults are the budget of every main experiment so far: 46.4M env steps,
    split evenly, which beat both a 12M and a 48M worker share.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--worker-steps", type=int, default=24_000_000, help="worker env steps")
    p.add_argument(
        "--worker-frame",
        choices=list(WORKER_VERSIONS),
        default=DEFAULT_FRAME,
        help="frame of the worker's inputs and action: the T's own or the world's",
    )
    p.add_argument(
        "--planner-env-steps",
        type=int,
        default=22_400_000,
        help="env steps simulated while training the planner",
    )
    p.add_argument("--worker-envs", type=int, default=8)
    p.add_argument("--planner-envs", type=int, default=16)
    p.add_argument("--planner-n-steps", type=int, default=128, help="decisions per env per rollout")
    p.add_argument(
        "--worker-checkpoint-freq",
        type=int,
        default=1_000_000,
        help="worker env steps between saves",
    )
    p.add_argument("--planner-checkpoint-freq", type=int, default=100_000, help="decisions")
    p.add_argument("--max-episode-steps", type=int, default=600)
    p.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    p.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-dir", type=Path, default=checkpoint_dir)
    p.add_argument("--run-name", default=None, help="default: a timestamp")
    p.add_argument(
        "--extend-from", type=Path, default=None, help="finished run to continue under --run-name"
    )
    return p


def train_worker_phase(
    out: Path, args: argparse.Namespace, env_cls, env_kwargs: dict, callbacks: list
) -> tuple[int, float]:
    """Trains a hierarchy's worker for `args.worker_steps` env steps (resumable).

    PPO with `WORKER_PPO` and the `MIN_STD` floor; seeded
    `component_seed(args.seed, 1)`. Saves a checkpoint every
    `args.worker_checkpoint_freq` env steps and `final_model.zip` at the end.

    Returns:
        `(env steps, wall seconds)`.
    """
    from cs5446_project.train_callbacks import MinStdCallback

    probe = env_cls(**env_kwargs)
    save_config(out, args, probe.config())
    probe.close()
    seed = component_seed(args.seed, 1)
    env = vec_env(env_cls, args.worker_envs, seed, env_kwargs)
    try:
        model, wall = learn_resumable(
            out,
            env,
            lambda e: ppo(e, seed, **WORKER_PPO),
            [*callbacks, MinStdCallback(MIN_STD)],
            args.worker_checkpoint_freq,
            timesteps=args.worker_steps,
        )
    finally:
        env.close()
    return int(model.num_timesteps), wall


def train_planner_phase(
    out: Path,
    args: argparse.Namespace,
    env_cls,
    env_kwargs: dict,
    ppo_kwargs: dict,
    callbacks: list,
) -> tuple[int, float]:
    """Trains a hierarchy's planner over its frozen worker until
    `args.planner_env_steps` env steps have been simulated (resumable).

    One planner step is one decision, so the budget is counted from each
    decision's `command_steps`, and the count is saved with each checkpoint.
    Seeded `component_seed(args.seed, 2)`; saves a checkpoint every
    `args.planner_checkpoint_freq` decisions and `final_model.zip` at the end.

    Returns:
        `(env steps, wall seconds)`.
    """
    from cs5446_project.train_callbacks import EpisodeInfoCallback, InfoSumCallback

    probe = env_cls(**env_kwargs)
    save_config(out, args, probe.config())
    probe.close()
    seed = component_seed(args.seed, 2)
    env = vec_env(env_cls, args.planner_envs, seed, env_kwargs)
    env_steps = InfoSumCallback(stop_at=args.planner_env_steps)
    try:
        _, wall = learn_resumable(
            out,
            env,
            lambda e: ppo(e, seed, n_steps=args.planner_n_steps, **ppo_kwargs),
            [env_steps, EpisodeInfoCallback(("max_coverage", "elapsed_steps")), *callbacks],
            args.planner_checkpoint_freq,
            env_steps=env_steps,
        )
    finally:
        env.close()
    (out / "env_steps.txt").write_text(f"{env_steps.total}\n")
    return env_steps.total, wall


def train_hierarchy(
    args: argparse.Namespace,
    worker_phase: Callable[[Path], tuple[int, float]],
    planner_phase: Callable[[Path, Path], tuple[int, float]],
    build: Callable,
) -> Path:
    """Worker first, then the planner over the frozen worker, then the evaluation.

    Training workers and planner in alternating rounds made no difference at
    this budget (E3), so this is the simpler sequential schedule. Finished
    phases are skipped and an interrupted one resumes (see the module docstring).

    Args:
        args: Parsed `hierarchy_parser` arguments.
        worker_phase: Trains the worker into a directory; returns
            `(env steps, wall seconds)`.
        planner_phase: Trains the planner into a directory over a worker
            model; returns `(env steps, wall seconds)`.
        build: Function from `(env, deterministic, run_dir)` to the agent.

    Returns:
        The run directory, with `worker/` and `planner/` runs.
    """
    run_dir = run_dir_for(args)
    save_config(run_dir, args)
    if args.extend_from:
        extend_run(
            args.extend_from, run_dir, args, {"worker": Path("worker"), "planner": Path("planner")}
        )
    log = PhaseLog(run_dir / "phases.csv")
    if "worker" not in log.done:
        log.add("worker", *worker_phase(run_dir / "worker"))
    if "planner" not in log.done:
        worker = run_dir / "worker" / "final_model.zip"
        log.add("planner", *planner_phase(run_dir / "planner", worker))
    if (run_dir / "eval.csv").is_file():
        print(f"{run_dir} is already trained and evaluated", flush=True)
        return run_dir
    final_evaluation(
        run_dir,
        lambda env, d: build(env, d, run_dir),
        args.eval_episodes,
        args.eval_seed,
        args.max_episode_steps,
        log.steps,
        log.wall,
    )
    return run_dir
