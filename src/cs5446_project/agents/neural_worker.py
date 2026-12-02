"""Low-level worker backed by the PPO policy trained by `train_macro.py`.

Also holds the checkpoint lookup shared by the learned agents.

Attributes:
    DEFAULT_CHECKPOINT: Where `train_macro.py` writes runs by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, override

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Worker
from cs5446_project.commands import VERSION, MacroCommand
from cs5446_project.env import Pose
from cs5446_project.registry import register_worker
from cs5446_project.worker_env import OBS_DIM, WORKER_VERSIONS, decode_action, worker_features

DEFAULT_CHECKPOINT = Path("checkpoints/macro")


def resolve_checkpoint(path: str | Path) -> Path:
    """Finds the model file to load from a checkpoint path.

    Args:
        path: A `.zip` model file, a run directory (uses `best_model.zip`,
            falling back to `final_model.zip`, then the newest periodic
            checkpoint), or a directory of runs (uses the newest run).

    Returns:
        Path to a `.zip` model file.

    Raises:
        FileNotFoundError: If no model is found under `path`.
    """
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("best_model.zip", "final_model.zip"):
            if (path / name).is_file():
                return path / name
        periodic = sorted(path.glob("ckpt_*_steps.zip"), key=lambda p: p.stat().st_mtime)
        if periodic:
            return periodic[-1]
        runs = sorted((p for p in path.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for run in reversed(runs):
            try:
                return resolve_checkpoint(run)
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f"no checkpoint under {path}")


def resolve_component(path: str | Path, component: str) -> Path:
    """Finds the model of one component (`"worker"` or `"planner"`) of a hierarchy run.

    Args:
        path: A `.zip` model file, the component's run directory, a
            hierarchy run (`<run>/<component>/`, or the older
            `<run>/r1/<component>/`), or a directory of hierarchy runs (the
            newest one that has the component).

    Returns:
        Path to a `.zip` model file.

    Raises:
        FileNotFoundError: If no model is found under `path`.
    """
    path = Path(path)
    if path.is_file():
        return path
    for sub in (path / component, path / "r1" / component):
        if sub.is_dir():
            return resolve_checkpoint(sub)
    if (path / "final_model.zip").is_file():
        return path / "final_model.zip"
    if path.is_dir():
        runs = sorted((p for p in path.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for run in reversed(runs):
            for sub in (run / component, run / "r1" / component):
                if (sub / "final_model.zip").is_file():
                    return sub / "final_model.zip"
    raise FileNotFoundError(f"no {component} checkpoint under {path}")


def task_config(model_path: Path) -> dict:
    """The `task` settings saved next to a model, or {} if there are none."""
    config_file = Path(model_path).parent / "config.json"
    if not config_file.is_file():
        return {}
    return json.loads(config_file.read_text()).get("task", {})


def check_compatible(model_path: Path, task: dict, obs_dim: int, commands: bool = True) -> str:
    """Raises ValueError unless the model was trained with a current layout.

    Checks the worker layout (one of `WORKER_VERSIONS`; a planner records
    the one of the worker it was trained over), the observation length and,
    for the macro-command hierarchy, the command interface.

    Args:
        model_path: The model, for the message.
        task: Its saved task settings (`task_config`).
        obs_dim: The observation length the current code builds.
        commands: Also require the current command interface.

    Returns:
        The worker frame the layout version stands for ("t" or "world").
    """
    frames = {version: frame for frame, version in WORKER_VERSIONS.items()}
    needs = {"obs_dim": obs_dim}
    if commands:
        needs["commands_version"] = VERSION
    wrong = {k: task.get(k) for k, v in needs.items() if task.get(k) != v}
    if task.get("worker_version") not in frames:
        wrong["worker_version"] = task.get("worker_version")
        needs["worker_version"] = f"one of {list(frames)}"
    if wrong:
        raise ValueError(
            f"{model_path} was trained with another command interface, worker layout or "
            f"observation layout (has {wrong}, needs {needs}); retrain it"
        )
    return frames[task["worker_version"]]


@register_worker("neural")
class NeuralWorker(Worker):
    """Executes macro-commands with one goal-conditioned PPO policy.

    The policy sees `worker_features(info, subgoal, command)` and outputs a
    pusher offset and a push size, decoded by `decode_action`, both in the
    frame the model was trained in (its saved `worker_version`).

    Args:
        action_space: The env's action space.
        checkpoint: A model `.zip`, a `train_macro.py` run directory or a
            directory of runs (the newest is used).
        deterministic: Use the policy mean instead of sampling.
        device: Torch device for inference.

    Raises:
        FileNotFoundError: If no model is found.
        ValueError: If the model was trained on another command interface or
            worker layout.

    Attributes:
        checkpoint_path: The loaded model file.
        frame: The model's observation and action frame, "t" or "world".
        worker_version: Its layout version (`WORKER_VERSIONS`).
    """

    def __init__(
        self,
        action_space: gym.Space,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        deterministic: bool = True,
        device: str = "cpu",
    ):
        super().__init__(action_space)
        # Imported lazily so the CLI starts fast when this worker isn't used.
        from stable_baselines3 import PPO

        try:
            self.checkpoint_path = resolve_component(checkpoint, "worker")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no worker checkpoint under {checkpoint}; "
                "train one with `uv run cs5446-train-macro`"
            ) from None
        self.frame = check_compatible(
            self.checkpoint_path, task_config(self.checkpoint_path), OBS_DIM
        )
        self.worker_version = WORKER_VERSIONS[self.frame]
        self.model = PPO.load(self.checkpoint_path, device=device)
        self.deterministic = deterministic

    @override
    def act(self, obs: Any, info: dict, command: MacroCommand, subgoal: Pose) -> np.ndarray:
        features = worker_features(info, subgoal, command, self.frame)
        action, _ = self.model.predict(features, deterministic=self.deterministic)
        target = decode_action(action, info, self.frame)
        low, high = self.action_space.low, self.action_space.high
        return np.clip(target, low, high).astype(self.action_space.dtype)
