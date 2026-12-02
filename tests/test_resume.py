"""Interrupted training runs continue from their newest checkpoint."""

import csv
import json
import signal
import subprocess
import sys

import pytest

from cs5446_project import train_callbacks, train_flat, train_macro
from cs5446_project.train_common import component_seed, read_progress


def _interrupt_after(monkeypatch, cls, calls: int):
    """Makes `cls._on_step` raise KeyboardInterrupt on its `calls`-th call."""
    original = cls._on_step
    count = {"n": 0}

    def on_step(self):
        count["n"] += 1
        if count["n"] == calls:
            raise KeyboardInterrupt
        return original(self)

    monkeypatch.setattr(cls, "_on_step", on_step)


def _flat_args(tmp_path, seed=0):
    return train_flat.parse_args([
        "--timesteps=2048", "--n-envs=1", "--checkpoint-freq=512", "--eval-freq=100000",
        "--final-eval-episodes=1", "--max-episode-steps=30", f"--seed={seed}",
        f"--checkpoint-dir={tmp_path}", "--run-name=flat", "--no-subproc",
    ])  # fmt: skip


def test_flat_resumes_where_it_stopped(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        _interrupt_after(m, train_callbacks.EpisodeInfoCallback, 1200)
        with pytest.raises(KeyboardInterrupt):
            train_flat.train(_flat_args(tmp_path))
    run = tmp_path / "flat"
    state = json.loads((run / "resume.json").read_text())
    # Interrupted at step 1200, mid-rollout: saved as of that rollout's start (1024).
    assert state["num_timesteps"] == 1024 and (run / state["model"]).is_file()
    assert not (run / "final_model.zip").exists() and not (run / "eval.csv").exists()

    train_flat.train(_flat_args(tmp_path))
    phases = list(csv.DictReader(open(run / "phases.csv")))
    assert [r["phase"] for r in phases] == ["flat"] and int(phases[0]["env_steps"]) == 2048
    assert (run / "eval.csv").is_file() and (run / "progress.until_1024.csv").is_file()
    steps = [float(r["time/total_timesteps"]) for r in read_progress(run)]
    assert steps == [1024, 2048]  # one continuous log, nothing repeated or skipped

    # A finished run is left alone; a different seed is refused.
    train_flat.train(_flat_args(tmp_path))
    assert len(list(csv.DictReader(open(run / "phases.csv")))) == 1
    with pytest.raises(ValueError, match="other arguments"):
        train_flat.train(_flat_args(tmp_path, seed=1))


def test_hierarchy_skips_finished_phases_and_resumes_the_planner(tmp_path, monkeypatch):
    args = train_macro.parse_args([
        "--worker-steps=2048", "--planner-env-steps=600", "--worker-envs=2",
        "--planner-envs=2", "--planner-n-steps=8", "--planner-checkpoint-freq=16",
        "--eval-episodes=1", "--max-episode-steps=40", f"--checkpoint-dir={tmp_path}",
        "--run-name=macro",
    ])  # fmt: skip
    with monkeypatch.context() as m:
        _interrupt_after(m, train_callbacks.EpisodeInfoCallback, 12)  # inside the planner phase
        with pytest.raises(KeyboardInterrupt):
            train_macro.train(args)
    run = tmp_path / "macro"
    worker_model = (run / "worker" / "final_model.zip").stat().st_mtime
    state = json.loads((run / "planner" / "resume.json").read_text())
    assert 0 < state["env_steps"] < 600

    train_macro.train(args)
    phases = {r["phase"]: int(r["env_steps"]) for r in csv.DictReader(open(run / "phases.csv"))}
    assert phases["worker"] == 2048
    # The env-step budget carries over: the planner stops at it, not 600 steps later.
    assert 600 <= phases["planner"] < 600 + 2 * 30
    assert (run / "worker" / "final_model.zip").stat().st_mtime == worker_model  # not retrained
    assert (run / "eval.csv").is_file()


def test_stopping_again_before_the_next_rollout_keeps_the_log(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        _interrupt_after(m, train_callbacks.EpisodeInfoCallback, 1200)
        with pytest.raises(KeyboardInterrupt):
            train_flat.train(_flat_args(tmp_path))
    # Stopped twice inside the first rollout after resuming: both save the same step again.
    for _ in range(2):
        with monkeypatch.context() as m:
            _interrupt_after(m, train_callbacks.EpisodeInfoCallback, 100)
            with pytest.raises(KeyboardInterrupt):
                train_flat.train(_flat_args(tmp_path))
    train_flat.train(_flat_args(tmp_path))
    steps = [float(r["time/total_timesteps"]) for r in read_progress(tmp_path / "flat")]
    assert steps == [1024, 2048]


_STOP_WITHIN_A_STEP = """
import os, signal, sys, threading, time
from pathlib import Path

import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from cs5446_project.train_common import learn_resumable, ppo


class Env(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,))
    action_space = gym.spaces.Box(-1, 1, (1,))

    def __init__(self, delay):
        self.delay = delay

    def reset(self, seed=None, options=None):
        return self.observation_space.sample() * 0, {}

    def step(self, action):
        time.sleep(self.delay)
        return self.observation_space.sample() * 0, 0.0, False, False, {}


class Stop(BaseCallback):
    def _on_step(self):
        threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM)).start()
        return True


env = SubprocVecEnv([lambda: Env(0.0), lambda: Env(1.0)])
try:
    learn_resumable(Path(sys.argv[1]), env, lambda e: ppo(e, 0, n_steps=64), [Stop()], 10**6, 10**6)
finally:
    env.close()
"""


def test_stopping_within_a_subprocess_step_ends_the_run(tmp_path):
    # The fast env has answered and the slow one has not: env.close() must not wait for both.
    stopped = subprocess.run(
        [sys.executable, "-c", _STOP_WITHIN_A_STEP, str(tmp_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    assert stopped.returncode == -signal.SIGINT
    assert (tmp_path / "resume.json").is_file()


def _flat_extension(tmp_path, source="flat", name="flat-ext", seed=0):
    return train_flat.parse_args([
        "--timesteps=4096", "--n-envs=1", "--checkpoint-freq=512", "--eval-freq=100000",
        "--final-eval-episodes=1", "--max-episode-steps=30", f"--seed={seed}",
        f"--checkpoint-dir={tmp_path}", f"--run-name={name}", "--no-subproc",
        f"--extend-from={tmp_path / source}",
    ])  # fmt: skip


def test_finished_flat_run_extends_without_touching_it(tmp_path, monkeypatch):
    train_flat.train(_flat_args(tmp_path))
    source = tmp_path / "flat"
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}

    with monkeypatch.context() as m:
        _interrupt_after(m, train_callbacks.EpisodeInfoCallback, 1200)  # extension interrupted too
        with pytest.raises(KeyboardInterrupt):
            train_flat.train(_flat_extension(tmp_path))
    train_flat.train(_flat_extension(tmp_path))

    assert {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()} == before
    run = tmp_path / "flat-ext"
    assert (run / "ckpt_2048_steps.zip").read_bytes() == before["final_model.zip"]
    phases = list(csv.DictReader(open(run / "phases.csv")))
    assert [(r["phase"], int(r["env_steps"])) for r in phases] == [("flat", 4096)]
    # The wall clock carries on from the finished run's.
    assert float(phases[0]["wall_s"]) > float(
        next(csv.DictReader(open(source / "phases.csv")))["wall_s"]
    )
    steps = [float(r["time/total_timesteps"]) for r in read_progress(run)]
    assert steps == [1024, 2048, 3072, 4096]  # one log across both runs
    assert (run / "eval.csv").is_file()


def test_extending_refuses_other_settings_and_unfinished_runs(tmp_path):
    train_flat.train(_flat_args(tmp_path))
    with pytest.raises(ValueError, match="other settings"):
        train_flat.train(_flat_extension(tmp_path, name="other-seed", seed=1))
    (tmp_path / "unfinished").mkdir()
    with pytest.raises(ValueError, match="not a finished run"):
        train_flat.train(_flat_extension(tmp_path, source="unfinished", name="from-nothing"))


def _macro_args(tmp_path, name, *extra, worker=2048, planner=600):
    return train_macro.parse_args([
        f"--worker-steps={worker}", f"--planner-env-steps={planner}", "--worker-envs=2",
        "--planner-envs=2", "--planner-n-steps=8", "--planner-checkpoint-freq=16",
        "--eval-episodes=1", "--max-episode-steps=40", f"--checkpoint-dir={tmp_path}",
        f"--run-name={name}", *extra,
    ])  # fmt: skip


@pytest.mark.parametrize("frame", ["t", "world"])
def test_hierarchy_extends_worker_then_planner_over_it(tmp_path, frame):
    train_macro.train(_macro_args(tmp_path, "macro", f"--worker-frame={frame}"))
    source = tmp_path / "macro"
    worker = (source / "worker" / "final_model.zip").read_bytes()
    extend = [f"--worker-frame={frame}", f"--extend-from={source}"]
    train_macro.train(_macro_args(tmp_path, "macro-ext", *extend, worker=4096, planner=1200))

    assert (source / "worker" / "final_model.zip").read_bytes() == worker
    run = tmp_path / "macro-ext"
    assert (run / "worker" / "ckpt_2048_steps.zip").read_bytes() == worker
    assert (run / "worker" / "final_model.zip").read_bytes() != worker
    phases = {r["phase"]: int(r["env_steps"]) for r in csv.DictReader(open(run / "phases.csv"))}
    assert phases["worker"] == 4096
    # Budgets are totals and the planner's env-step count carries over.
    assert 1200 <= phases["planner"] < 1200 + 2 * 30
    steps = [
        float(r["time/env_steps"])
        for r in read_progress(run / "planner")
        if r.get("time/env_steps")
    ]
    assert steps == sorted(steps) and steps[0] < 600 < steps[-1]
    planner = json.loads((run / "planner" / "config.json").read_text())
    assert planner["task"]["worker_checkpoint"] == str(run / "worker" / "final_model.zip")
    assert (run / "eval.csv").is_file()


def test_extending_refuses_a_worker_in_another_frame(tmp_path):
    train_macro.train(_macro_args(tmp_path, "macro"))
    args = _macro_args(
        tmp_path, "macro-ext", "--worker-frame=world", f"--extend-from={tmp_path / 'macro'}"
    )
    with pytest.raises(ValueError, match="other settings"):
        train_macro.train(args)
    # Runs from before --worker-frame don't record it, so their worker's version has to catch this.
    # Both frames have the same input size, so loading the model would not.
    path = tmp_path / "macro" / "config.json"
    config = json.loads(path.read_text())
    del config["worker_frame"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="worker-frame=world"):
        train_macro.train(args)


def test_component_seeds_never_overlap_between_runs():
    # Flat (8 envs), worker (8) and planner (16): no two seeds share a training env seed.
    for offset, n_envs in ((0, 8), (1, 8), (2, 16)):
        envs = [set(range(component_seed(s, offset), component_seed(s, offset) + n_envs))
                for s in range(5)]  # fmt: skip
        assert sum(map(len, envs)) == len(set().union(*envs))
    # Seed 0 keeps the seeds of the runs made before the spacing.
    assert [component_seed(0, k) for k in range(3)] == [0, 1, 2]
