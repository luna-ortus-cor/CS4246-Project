"""Greedy oracle planner over the macro-commands (upper bound for other planners)."""

from __future__ import annotations

from typing import Any, override

import numpy as np

from cs5446_project.agents.base import Planner
from cs5446_project.commands import MacroCommand, subgoal_for
from cs5446_project.env import Pose, wrap_angle
from cs5446_project.registry import register_planner

# T's centre of mass in its body frame, and the cost units: 30 px of centre-of-mass
# distance weighs the same as 20 degrees. These are the units the frozen interface
# was evaluated with.
T_COM = np.array([0.0, 45.0])
COST_PX, COST_RAD = 30.0, float(np.deg2rad(20.0))


def _com(pose: Pose) -> np.ndarray:
    c, s = np.cos(pose.theta), np.sin(pose.theta)
    return np.array([pose.x, pose.y]) + np.array([[c, -s], [s, c]]) @ T_COM


def pose_cost(pose: Pose, goal: Pose) -> float:
    """Distance to the goal: centre-of-mass distance / COST_PX + angle / COST_RAD."""
    pos = float(np.linalg.norm(_com(goal) - _com(pose)))
    return pos / COST_PX + abs(wrap_angle(goal.theta - pose.theta)) / COST_RAD


@register_planner("greedy")
class GreedyPlanner(Planner):
    """Picks the command whose subgoal is closest to the goal (no learning).

    One-step lookahead on the true pose, assuming the worker reaches the
    subgoal exactly. With a good worker this is the ceiling for planners on
    this interface (~97% success with Rui Feng's scripted worker, contained
    physics), and its rollouts are (state, command) data for distillation.
    """

    @override
    def plan(self, obs: Any, info: dict) -> MacroCommand:
        pose = Pose.from_array(info["block_pose"])
        goal = Pose.from_array(info["goal_pose"])
        return min(MacroCommand, key=lambda c: pose_cost(subgoal_for(c, pose, goal), goal))
