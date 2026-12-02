"""Planner + Worker composed into a single `Agent`."""

from __future__ import annotations

import time
from typing import Any, override

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Agent, Planner, Worker
from cs5446_project.commands import (
    STEPS_PER_COMMAND,
    MacroCommand,
    command_done,
    subgoal_for,
)
from cs5446_project.env import DEFAULT_CONTROL_HZ, Pose
from cs5446_project.perception import PixelPerception, is_image_space
from cs5446_project.registry import register_agent


@register_agent("hierarchical")
class HierarchicalAgent(Agent):
    """Asks the planner for a command, then lets the worker run it.

    Follows the frozen command interface (`commands.py`): the subgoal comes
    from `subgoal_for`, and a new command is requested when `command_done`
    holds or after `max_steps_per_command` env steps, whichever comes first.
    `Worker.is_done` is not consulted, so every worker is judged the same way.

    With image observations (`obs_type` "pixels" or "pixels_agent_pos"),
    the agent sees only the frame: every step, `PixelPerception` reads the
    T pose, goal pose and pusher position and velocity off it, and that
    estimate replaces the env's `info` for the planner, the worker and the
    subgoal. With other observation types they get the env's true state in
    `info`.

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
        planner: High-level policy choosing macro-commands.
        worker: Low-level policy executing them.
        max_steps_per_command: Env-step budget per command before re-planning.
        control_hz: Env actions per second, for the pusher velocity
            estimated from frames.

    Attributes:
        command: The command currently being executed, or None before the
            first step of an episode.
        subgoal: Target block pose for `command`.
        command_steps: Env steps spent on `command` so far.
        new_command: Whether the latest `act` call issued a new command.
        perception: Reads the state from frames, or None when observations
            aren't images.
        perceived: The latest state read from a frame, or None.
        decisions: Commands issued so far this episode.
        planner_time_s: Wall time spent in `planner.plan` this episode.
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        planner: Planner,
        worker: Worker,
        max_steps_per_command: int = STEPS_PER_COMMAND,
        control_hz: int = DEFAULT_CONTROL_HZ,
    ):
        super().__init__(observation_space, action_space)
        self.planner = planner
        self.worker = worker
        self.max_steps_per_command = max_steps_per_command
        self.command: MacroCommand | None = None
        self.subgoal: Pose | None = None
        self.command_steps = 0
        self.new_command = False
        self.perception = PixelPerception(control_hz) if is_image_space(observation_space) else None
        self.perceived: dict | None = None
        self.decisions = 0
        self.planner_time_s = 0.0

    @override
    def reset(self, seed: int | None = None) -> None:
        self.planner.reset(seed)
        # Offset so planner and worker RNGs differ under the same episode seed.
        self.worker.reset(None if seed is None else seed + 1)
        self.command = None
        self.subgoal = None
        self.command_steps = 0
        self.perceived = None
        if self.perception is not None:
            self.perception.reset()
        self.decisions = 0
        self.planner_time_s = 0.0

    @override
    def act(self, obs: Any, info: dict) -> np.ndarray:
        if self.perception is not None:
            # Nothing from the env's true state gets past this point.
            info = self.perceived = self.perception.observe(obs)
        self.new_command = (
            self.command is None
            or self.command_steps >= self.max_steps_per_command
            or command_done(self.command, Pose.from_array(info["block_pose"]), self.subgoal)
        )
        if self.new_command:
            t0 = time.perf_counter()
            self.command = self.planner.plan(obs, info)
            self.planner_time_s += time.perf_counter() - t0
            self.decisions += 1
            self.subgoal = subgoal_for(
                self.command,
                Pose.from_array(info["block_pose"]),
                Pose.from_array(info["goal_pose"]),
            )
            self.command_steps = 0
            self.worker.start(self.command, self.subgoal, obs, info)

        self.command_steps += 1
        return self.worker.act(obs, info, self.command, self.subgoal)

    @override
    def step_info(self) -> dict:
        record = {
            "command": self.command.value,
            "command_index": self.command.index,
            "direction": self.command.direction.value,
            "rotation": self.command.rotation.value,
            "new_command": self.new_command,
            "subgoal": self.subgoal.to_array(),
        }
        if self.perceived is not None:
            record["perceived_block_pose"] = self.perceived["block_pose"]
            record["perceived_goal_pose"] = self.perceived["goal_pose"]
        return record

    @override
    def episode_stats(self) -> dict[str, float]:
        stats = {"decisions": self.decisions, "planner_time_s": self.planner_time_s}
        stats.update({f"planner_{k}": v for k, v in self.planner.episode_stats().items()})
        return stats
