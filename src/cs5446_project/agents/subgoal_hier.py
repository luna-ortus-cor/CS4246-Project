"""Continuous-subgoal hierarchical agent (see `subgoal_env.py`).

A PPO planner picks a target pose for the T every `HORIZON` env steps (or
sooner, once the target is reached); a PPO goal-conditioned worker pushes
toward it. Both are trained by `train_subgoal.py`.

Attributes:
    DEFAULT_CHECKPOINT: Where `train_subgoal.py` writes runs by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, override

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Agent
from cs5446_project.agents.neural_worker import check_compatible, resolve_component, task_config
from cs5446_project.env import Pose
from cs5446_project.registry import register_agent
from cs5446_project.subgoal_env import (
    HORIZON,
    PLANNER_OBS_DIM,
    WORKER_OBS_DIM,
    decode_planner_action,
    planner_obs,
    target_reached,
    worker_features,
)
from cs5446_project.worker_env import decode_action

DEFAULT_CHECKPOINT = Path("checkpoints/subgoal")


@register_agent("subgoal_hier")
class SubgoalHierarchicalAgent(Agent):
    """Planner proposes continuous target poses; one worker reaches them.

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
        checkpoint: A `train_subgoal.py` run directory, or a directory of runs
            (the newest is used).
        planner_checkpoint: Planner model `.zip`, overriding `checkpoint`'s
            (its run's `config.json` gives the horizon and time limit it was
            trained with).
        worker_checkpoint: Worker model `.zip`, overriding `checkpoint`'s.
        deterministic: Use the policy means instead of sampling.

    Raises:
        ValueError: If either model was trained with another worker layout.

    Attributes:
        worker_frame: The worker model's observation and action frame, "t"
            or "world" (from its saved `worker_version`).
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        planner_checkpoint: str | Path | None = None,
        worker_checkpoint: str | Path | None = None,
        deterministic: bool = True,
    ):
        super().__init__(observation_space, action_space)
        from stable_baselines3 import PPO

        planner_checkpoint = resolve_component(planner_checkpoint or checkpoint, "planner")
        worker_checkpoint = resolve_component(worker_checkpoint or checkpoint, "worker")
        task = task_config(planner_checkpoint)
        check_compatible(planner_checkpoint, task, PLANNER_OBS_DIM, commands=False)
        self.worker_frame = check_compatible(
            worker_checkpoint, task_config(worker_checkpoint), WORKER_OBS_DIM, commands=False
        )
        self.horizon = int(task.get("horizon", HORIZON))
        self.max_episode_steps = int(task.get("max_episode_steps", 600))
        self.planner = PPO.load(planner_checkpoint, device="cpu")
        self.worker = PPO.load(worker_checkpoint, device="cpu")
        self.deterministic = deterministic
        self.reset()

    @override
    def reset(self, seed: int | None = None) -> None:
        self.subgoal: Pose | None = None
        self.steps = 0
        self._last = None
        self._last_reached = False

    @override
    def act(self, obs: Any, info: dict) -> np.ndarray:
        if self.subgoal is not None and target_reached(info, self.subgoal):
            self._last_reached = True
            self.subgoal = None
        if self.subgoal is None or self.steps >= self.horizon:
            if self.subgoal is not None:
                self._last_reached = False  # ran out of steps
            features = planner_obs(info, self._last, self._last_reached, self.max_episode_steps)
            action, _ = self.planner.predict(features, deterministic=self.deterministic)
            self._last = np.asarray(action, dtype=np.float64)
            self.subgoal = decode_planner_action(action, info)
            self.steps = 0
        a, _ = self.worker.predict(
            worker_features(info, self.subgoal, self.worker_frame), deterministic=self.deterministic
        )
        self.steps += 1
        target = decode_action(a, info, self.worker_frame)
        low, high = self.action_space.low, self.action_space.high
        return np.clip(target, low, high).astype(self.action_space.dtype)
