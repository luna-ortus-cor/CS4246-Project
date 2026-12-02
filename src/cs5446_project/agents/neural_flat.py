"""Flat (single-network) agent backed by a PPO policy trained with `train_flat.py`.

Attributes:
    DEFAULT_CHECKPOINT: Where `train_flat.py` writes runs by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, override

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Agent
from cs5446_project.agents.neural_worker import resolve_checkpoint
from cs5446_project.flat_env import FLAT_VERSION, OBS_DIM, decode_flat_action, flat_features
from cs5446_project.registry import register_agent

DEFAULT_CHECKPOINT = Path("checkpoints/flat")


@register_agent("neural_flat")
class NeuralFlatAgent(Agent):
    """Moves the pusher directly with one PPO policy, no planner or commands.

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
        checkpoint: A model `.zip`, a run directory or a directory of runs
            (the newest is used).
        deterministic: Use the policy mean instead of sampling.
        device: Torch device for inference.

    Raises:
        FileNotFoundError: If no model is found.
        ValueError: If the model was trained with another observation layout.
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        deterministic: bool = True,
        device: str = "cpu",
    ):
        super().__init__(observation_space, action_space)
        from stable_baselines3 import PPO

        try:
            self.checkpoint_path = resolve_checkpoint(checkpoint)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no flat-agent checkpoint under {checkpoint}; "
                "train one with `uv run cs5446-train-flat`"
            ) from None
        config_file = self.checkpoint_path.parent / "config.json"
        task = json.loads(config_file.read_text())["task"] if config_file.is_file() else {}
        if task.get("flat_version") != FLAT_VERSION or task.get("obs_dim") != OBS_DIM:
            raise ValueError(
                f"{self.checkpoint_path} was trained with another observation layout (needs "
                f"{FLAT_VERSION}, {OBS_DIM} inputs); retrain with `uv run cs5446-train-flat`"
            )
        self.max_episode_steps = int(task.get("max_episode_steps", 600))
        self.model = PPO.load(self.checkpoint_path, device=device)
        self.deterministic = deterministic
        self.reset()

    @override
    def reset(self, seed: int | None = None) -> None:
        self._last = None

    @override
    def act(self, obs: Any, info: dict) -> np.ndarray:
        features = flat_features(info, self.max_episode_steps, self._last)
        action, _ = self.model.predict(features, deterministic=self.deterministic)
        self._last = np.asarray(action, dtype=np.float64)
        target = decode_flat_action(action, info)
        low, high = self.action_space.low, self.action_space.high
        return np.clip(target, low, high).astype(self.action_space.dtype)
