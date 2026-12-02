"""Naive random baselines: a flat random agent and a random planner/worker pair."""

from __future__ import annotations

from typing import Any, override

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Agent, Planner, Worker
from cs5446_project.commands import MacroCommand
from cs5446_project.env import Pose
from cs5446_project.registry import register_agent, register_planner, register_worker


@register_agent("random")
class RandomAgent(Agent):
    """Flat baseline that moves the pusher to a uniformly random point each step.

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
    """

    def __init__(self, observation_space: gym.Space, action_space: gym.Space):
        super().__init__(observation_space, action_space)
        self.rng = np.random.default_rng()

    @override
    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    @override
    def act(self, obs: Any, info: dict) -> np.ndarray:
        low, high = self.action_space.low, self.action_space.high
        return self.rng.uniform(low, high).astype(self.action_space.dtype)


@register_planner("random")
class RandomPlanner(Planner):
    """Planner that picks a macro-command uniformly at random."""

    def __init__(self):
        self.rng = np.random.default_rng()

    @override
    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    @override
    def plan(self, obs: Any, info: dict) -> MacroCommand:
        return MacroCommand.from_index(int(self.rng.integers(len(MacroCommand))))


@register_worker("random")
class RandomWorker(Worker):
    """Placeholder worker that jabs at random points around the block.

    It ignores the command; replace it with the scripted controller or RL
    worker.

    Args:
        action_space: The env's action space.
        noise_std: Std dev (pixels) of the Gaussian offset from the block centre.
    """

    def __init__(self, action_space: gym.Space, noise_std: float = 60.0):
        super().__init__(action_space)
        self.noise_std = noise_std
        self.rng = np.random.default_rng()

    @override
    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    @override
    def act(self, obs: Any, info: dict, command: MacroCommand, subgoal: Pose) -> np.ndarray:
        target = info["block_pose"][:2] + self.rng.normal(0.0, self.noise_std, size=2)
        low, high = self.action_space.low, self.action_space.high
        return np.clip(target, low, high).astype(self.action_space.dtype)
