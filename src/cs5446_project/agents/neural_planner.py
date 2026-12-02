"""High-level planner backed by the PPO policy trained by `train_macro.py`.

Attributes:
    DEFAULT_CHECKPOINT: Where `train_macro.py` writes runs by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, override

from cs5446_project.agents.base import Planner
from cs5446_project.agents.neural_worker import (
    DEFAULT_CHECKPOINT,
    check_compatible,
    resolve_component,
    task_config,
)
from cs5446_project.commands import MacroCommand, command_done, subgoal_for
from cs5446_project.env import Pose
from cs5446_project.planner_env import OBS_DIM, planner_features
from cs5446_project.registry import register_planner


@register_planner("neural")
class NeuralPlanner(Planner):
    """Picks macro-commands with a PPO policy over the 26 commands.

    The policy sees `planner_features`: the goal error, T and goal poses,
    pusher, coverage, time left and its own previous command with whether
    that command was done. It was trained with a particular worker executing
    the commands (recorded in the run's `config.json`); it works best with
    the same one.

    Args:
        checkpoint: A model `.zip`, a `train_macro.py` run directory or a
            directory of runs (the newest is used).
        deterministic: Pick the most likely command instead of sampling.
        device: Torch device for inference.

    Raises:
        FileNotFoundError: If no model is found.
        ValueError: If the model was trained on another command interface or
            over a worker with another layout.
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        deterministic: bool = True,
        device: str = "cpu",
    ):
        from stable_baselines3 import PPO

        try:
            self.checkpoint_path = resolve_component(checkpoint, "planner")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no planner checkpoint under {checkpoint}; "
                "train one with `uv run cs5446-train-macro`"
            ) from None
        task = task_config(self.checkpoint_path)
        check_compatible(self.checkpoint_path, task, OBS_DIM)
        self.max_episode_steps = int(task.get("max_episode_steps", 600))
        self.model = PPO.load(self.checkpoint_path, device=device)
        self.deterministic = deterministic
        self.reset()

    @override
    def reset(self, seed: int | None = None) -> None:
        self._last: MacroCommand | None = None
        self._last_subgoal: Pose | None = None

    @override
    def plan(self, obs: Any, info: dict) -> MacroCommand:
        block = Pose.from_array(info["block_pose"])
        done = self._last is not None and command_done(self._last, block, self._last_subgoal)
        features = planner_features(info, self._last, done, self.max_episode_steps)
        action, _ = self.model.predict(features, deterministic=self.deterministic)
        command = MacroCommand.from_index(int(action))
        self._last = command
        self._last_subgoal = subgoal_for(command, block, Pose.from_array(info["goal_pose"]))
        return command
