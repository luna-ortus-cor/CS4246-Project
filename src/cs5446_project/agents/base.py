"""Interfaces every algorithm implements.

- `Agent`: maps `(obs, info)` to a low-level env action. Flat baselines
  (PPO, SAC, diffusion policy, ...) implement this.
- `Planner`: high-level, maps `(obs, info)` to a `MacroCommand` (LLM,
  distilled net, ...).
- `Worker`: low-level, maps `(obs, info, command, subgoal)` to an env action
  (scripted controller, RL worker, ...).

`HierarchicalAgent` (in hierarchical.py) composes a Planner and a Worker into
an `Agent`, so the rollout/eval code treats flat and hierarchical alike. With
image observations it reads the state off each frame (`perception.py`) and
passes that to the planner and worker as `info`, in place of the env's.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np

from cs5446_project.commands import MacroCommand
from cs5446_project.env import Pose


class Agent(ABC):
    """Maps observations to env actions (pusher target position in [0, 512]^2).

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
    """

    def __init__(self, observation_space: gym.Space, action_space: gym.Space):
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, seed: int | None = None) -> None:  # noqa: B027  (optional hook)
        """Resets per-episode state; called at the start of every episode.

        Args:
            seed: Episode seed, for seeding any internal RNG.
        """

    @abstractmethod
    def act(self, obs: Any, info: dict) -> np.ndarray:
        """Chooses the next env action.

        Args:
            obs: Current observation.
            info: Current info dict (see `PoseInfoWrapper` for its keys).

        Returns:
            Pusher target position `[x, y]`.
        """

    def step_info(self) -> dict:
        """Returns extra data to log with the latest transition.

        Returns:
            Dict merged into the recorded transition, e.g. the current command.
        """
        return {}

    def episode_stats(self) -> dict[str, float]:
        """Returns per-episode numbers for the benchmark, read after each episode.

        Returns:
            Numeric stats for the episode just finished, e.g. planner decisions.
            `benchmark.py` averages each key over episodes.
        """
        return {}


class Planner(ABC):
    """High-level policy that issues macro-commands."""

    def reset(self, seed: int | None = None) -> None:  # noqa: B027  (optional hook)
        """Resets per-episode state; called at the start of every episode.

        Args:
            seed: Episode seed, for seeding any internal RNG.
        """

    @abstractmethod
    def plan(self, obs: Any, info: dict) -> MacroCommand:
        """Chooses the next macro-command.

        Args:
            obs: Current observation.
            info: Current info dict (see `PoseInfoWrapper` for its keys).

        Returns:
            The command for the worker to execute next.
        """

    def episode_stats(self) -> dict[str, float]:
        """Returns per-episode planner numbers for the benchmark (optional hook).

        Read after each episode, before the next `reset`. An LLM planner can
        report e.g. `{"input_tokens": ..., "output_tokens": ..., "cost_usd": ...,
        "fallbacks": ...}`; they appear in the benchmark as `planner_<key>`.

        Returns:
            Numeric stats for the episode just finished.
        """
        return {}


class Worker(ABC):
    """Low-level policy that executes one macro-command at a time.

    Args:
        action_space: The env's action space.
    """

    def __init__(self, action_space: gym.Space):
        self.action_space = action_space

    def reset(self, seed: int | None = None) -> None:  # noqa: B027  (optional hook)
        """Resets per-episode state; called at the start of every episode.

        Args:
            seed: Episode seed, for seeding any internal RNG.
        """

    def start(  # noqa: B027  (optional hook)
        self, command: MacroCommand, subgoal: Pose, obs: Any, info: dict
    ) -> None:
        """Prepares to execute a newly issued command.

        Args:
            command: The command just issued by the planner.
            subgoal: Target block pose for this command.
            obs: Observation at the time the command was issued.
            info: Info dict at the time the command was issued.
        """

    @abstractmethod
    def act(self, obs: Any, info: dict, command: MacroCommand, subgoal: Pose) -> np.ndarray:
        """Chooses the next env action while executing `command`.

        Args:
            obs: Current observation.
            info: Current info dict (see `PoseInfoWrapper` for its keys).
            command: The command being executed.
            subgoal: Target block pose for this command.

        Returns:
            Pusher target position `[x, y]`.
        """

    def is_done(self, obs: Any, info: dict, command: MacroCommand, subgoal: Pose) -> bool:
        """Reports whether the current command is complete.

        Not used for re-planning: since commands-v1, `HierarchicalAgent`
        re-plans on `commands.command_done` or the step budget, the same for
        every worker. Workers may still implement it for their own logging.

        Args:
            obs: Current observation.
            info: Current info dict.
            command: The command being executed.
            subgoal: Target block pose for this command.

        Returns:
            True to have the planner issue a new command.
        """
        return False
