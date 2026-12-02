"""Deployable agents backed by the RL checkpoints in `rl/` (no simulator access).

- `LearnedWorker` (`--worker td3`): the TD3 child as a `Worker`, so any planner
  (greedy, LLM, ...) can drive it through the frozen macro-command interface.
- `HRLAgent` (`--agent hrl`): learned parent + learned child on continuous
  subgoals, the policy trained by `rl.hrl.HRLTrainer`.

Both read `vel_agent`, `pos_agent` and `block_pose` from `info`.
"""

from __future__ import annotations

from typing import Any, override

import gymnasium as gym
import numpy as np
import torch

from cs5446_project.agents.base import Agent, Worker
from cs5446_project.env import Pose
from cs5446_project.registry import register_agent, register_worker
from cs5446_project.rl import features as F
from cs5446_project.rl.td3 import TD3, load_policy


def _state7(info: dict) -> torch.Tensor:
    return torch.as_tensor(
        np.array([*info["pos_agent"], *info["vel_agent"], *info["block_pose"]], dtype=np.float32)
    )


@register_worker("td3")
class LearnedWorker(Worker):
    """Executes macro-command subgoals with the TD3 child.

    Args:
        action_space: The env's action space.
        checkpoint: Path of a checkpoint with a `child` blob (`rl.td3.save_policy`).
    """

    def __init__(self, action_space: gym.Space, checkpoint: str):
        super().__init__(action_space)
        blobs = load_policy(checkpoint)
        self.child = TD3.from_state_dict(blobs["child"])
        self.power = blobs.get("config", {}).get("act_power", 1.0)

    @override
    def act(self, obs: Any, info: dict, command, subgoal: Pose) -> np.ndarray:
        s = _state7(info)
        g = torch.as_tensor(subgoal.to_array(), dtype=torch.float32)
        a = torch.as_tensor(self.child.act(F.child_features(s, g)))
        target = F.child_target(s, a, self.power).numpy()
        return np.clip(target, self.action_space.low, self.action_space.high).astype(
            self.action_space.dtype
        )


@register_agent("hrl")
class HRLAgent(Agent):
    """Learned parent over learned child, replanning every `c` steps.

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
        checkpoint: Path of a checkpoint with `child` and `parent` blobs.
        c: Child steps per parent decision.
    """

    def __init__(
        self, observation_space: gym.Space, action_space: gym.Space, checkpoint: str, c: int = 20
    ):
        super().__init__(observation_space, action_space)
        blobs = load_policy(checkpoint)
        self.child = TD3.from_state_dict(blobs["child"])
        self.parent = TD3.from_state_dict(blobs["parent"])
        self.power = blobs.get("config", {}).get("act_power", 1.0)
        self.c = c
        self.t = 0
        self.subgoal: torch.Tensor | None = None
        self.parent_action: np.ndarray | None = None

    @override
    def reset(self, seed: int | None = None) -> None:
        self.t, self.subgoal, self.parent_action = 0, None, None

    @override
    def act(self, obs: Any, info: dict) -> np.ndarray:
        s = _state7(info)
        if self.t % self.c == 0:
            self.parent_action = self.parent.act(F.parent_features(s))
            self.subgoal = F.subgoal_from_action(
                F.block_pose(s), F.GOAL, torch.as_tensor(self.parent_action)
            )
        self.t += 1
        a = torch.as_tensor(self.child.act(F.child_features(s, self.subgoal)))
        target = F.child_target(s, a, self.power).numpy()
        return np.clip(target, self.action_space.low, self.action_space.high).astype(
            self.action_space.dtype
        )

    @override
    def step_info(self) -> dict:
        return {
            "parent_action": self.parent_action,
            "subgoal": None if self.subgoal is None else self.subgoal.numpy(),
            "new_command": (self.t - 1) % self.c == 0,
        }
