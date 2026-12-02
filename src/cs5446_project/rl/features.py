"""Shared feature maps, action decoding and costs for the RL child and parent.

Everything works on batched torch tensors with arbitrary leading dimensions.

State layout (`state7`): `[agent_x, agent_y, agent_vx, agent_vy, block_x, block_y,
block_theta]`, the first seven entries of `sim.SimState.to_array()`. Poses are
`(x, y, theta)` of the T's body origin, as in `info["block_pose"]`.

Child (low level): sees the pusher and the subgoal in the T's frame, and
outputs a pusher displacement in the T's frame. Parent (high level): sees the
pose error to the goal and outputs a relative subgoal.

Attributes:
    ACT_SCALE: Pixels of pusher target displacement per unit of child action.
    SUBGOAL_SCALE: `(px, px, rad)` per unit of parent action: the macro-command
        step sizes of `commands-v1`, so the continuous subgoal box contains
        every `MacroCommand` subgoal.
    CHILD_DIM, PARENT_DIM: Feature sizes.
    GOAL: gym-pusht's fixed goal pose as a tensor.
"""

from __future__ import annotations

import math

import torch

from cs5446_project.agents.greedy_planner import COST_PX, COST_RAD, T_COM
from cs5446_project.commands import GOAL_POSE, ROTATE_STEP, TRANSLATE_STEP

ACT_SCALE = 50.0
SUBGOAL_SCALE = torch.tensor([TRANSLATE_STEP, TRANSLATE_STEP, ROTATE_STEP], dtype=torch.float32)
CHILD_DIM = 11
PARENT_DIM = 12
GOAL = torch.tensor([GOAL_POSE.x, GOAL_POSE.y, GOAL_POSE.theta], dtype=torch.float32)
_T_COM = torch.tensor(T_COM, dtype=torch.float32)


def wrap(x: torch.Tensor) -> torch.Tensor:
    """Wraps angles to [-pi, pi)."""
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def _to_frame(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
    """Vector `(x, y)` expressed in the frame of a body at angle theta."""
    return c * x + s * y, -s * x + c * y


def block_pose(state: torch.Tensor) -> torch.Tensor:
    """`(..., 3)` T pose of `(..., >=7)` states."""
    return state[..., 4:7]


def com(pose: torch.Tensor) -> torch.Tensor:
    """Centre of mass `(..., 2)` of the T at `(..., 3)` poses."""
    c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    off_x = c * _T_COM[0] - s * _T_COM[1]
    off_y = s * _T_COM[0] + c * _T_COM[1]
    return pose[..., :2] + torch.stack([off_x, off_y], dim=-1)


def pose_cost(pose: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Distance between poses, in the planner's units (see `greedy_planner`).

    Centre-of-mass distance / 30 px plus angle error / 20 degrees; 0 at the target.
    """
    pos = torch.linalg.norm(com(pose) - com(target), dim=-1)
    return pos / COST_PX + wrap(target[..., 2] - pose[..., 2]).abs() / COST_RAD


def reached(
    pose: torch.Tensor, target: torch.Tensor, pos_tol: float = 5.0, ang_deg: float = 3.0
) -> torch.Tensor:
    """Whether poses are within the `commands.DONE_TIGHT` tolerance (5 px, 3 deg) of `target`."""
    close = torch.linalg.norm(pose[..., :2] - target[..., :2], dim=-1) <= pos_tol
    return close & (wrap(target[..., 2] - pose[..., 2]).abs() <= math.radians(ang_deg))


def child_features(state: torch.Tensor, subgoal: torch.Tensor) -> torch.Tensor:
    """Egocentric child inputs `(..., CHILD_DIM)`.

    Args:
        state: `(..., 7)` states.
        subgoal: `(..., 3)` absolute subgoal poses.
    """
    ax, ay, vx, vy, bx, by, th = (state[..., i] for i in range(7))
    c, s = torch.cos(th), torch.sin(th)
    rel = _to_frame(ax - bx, ay - by, c, s)
    vel = _to_frame(vx, vy, c, s)
    err = _to_frame(subgoal[..., 0] - bx, subgoal[..., 1] - by, c, s)
    dth = wrap(subgoal[..., 2] - th) / ROTATE_STEP
    return torch.stack(
        [
            rel[0] / 100, rel[1] / 100, vel[0] / 200, vel[1] / 200,
            err[0] / TRANSLATE_STEP, err[1] / TRANSLATE_STEP, dth,
            bx / 256 - 1, by / 256 - 1, c, s,
        ],
        dim=-1,
    )  # fmt: skip


def _curve(a: torch.Tensor, power: float) -> torch.Tensor:
    """Signed power `sign(a) |a|^power`; with power > 1 small actions give finer pushes."""
    return a if power == 1.0 else torch.sign(a) * a.abs().pow(power)


def child_target(state: torch.Tensor, action: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Pusher target `(..., 2)` from child actions in `[-1, 1]^2` (T-frame displacement).

    Args:
        state: `(..., 7)` states.
        action: `(..., 2)` child actions.
        power: Action curve exponent (see `_curve`); 1 is linear.
    """
    action = _curve(action, power)
    th = state[..., 6]
    c, s = torch.cos(th), torch.sin(th)
    dx = ACT_SCALE * (c * action[..., 0] - s * action[..., 1])
    dy = ACT_SCALE * (s * action[..., 0] + c * action[..., 1])
    return torch.stack([state[..., 0] + dx, state[..., 1] + dy], dim=-1).clamp(0.0, 512.0)


def action_from_target(
    state: torch.Tensor, target: torch.Tensor, power: float = 1.0
) -> torch.Tensor:
    """Inverse of `child_target` (before clamping): child action `(..., 2)`, clipped to [-1, 1]."""
    th = state[..., 6]
    c, s = torch.cos(th), torch.sin(th)
    x, y = _to_frame(target[..., 0] - state[..., 0], target[..., 1] - state[..., 1], c, s)
    a = (torch.stack([x, y], dim=-1) / ACT_SCALE).clamp(-1.0, 1.0)
    return _curve(a, 1.0 / power)


def parent_features(state: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
    """Parent inputs `(..., PARENT_DIM)`: goal error in the T's frame, pusher, pose.

    Args:
        state: `(..., 7)` states.
        goal: `(..., 3)` goal poses; defaults to the fixed goal.
    """
    if goal is None:
        goal = GOAL.to(state.device).expand(*state.shape[:-1], 3)
    ax, ay, _, _, bx, by, th = (state[..., i] for i in range(7))
    c, s = torch.cos(th), torch.sin(th)
    rel = _to_frame(ax - bx, ay - by, c, s)
    err = _to_frame(goal[..., 0] - bx, goal[..., 1] - by, c, s)
    dth = wrap(goal[..., 2] - th)
    return torch.stack(
        [
            rel[0] / 100, rel[1] / 100, err[0] / 200, err[1] / 200, dth / math.pi,
            bx / 256 - 1, by / 256 - 1, ax / 256 - 1, ay / 256 - 1, c, s,
            pose_cost(block_pose(state), goal) / 5,
        ],
        dim=-1,
    )  # fmt: skip


def subgoal_from_action(
    pose: torch.Tensor, goal: torch.Tensor, action: torch.Tensor, cap: bool = True
) -> torch.Tensor:
    """Absolute subgoal pose from a relative parent action in `[-1, 1]^3`.

    With `cap`, each component pointing toward the goal is limited to the
    remaining error on it, as `commands.subgoal_for` does, so a subgoal never
    overshoots the goal.

    Args:
        pose: `(..., 3)` current T pose.
        goal: `(..., 3)` goal pose.
        action: `(..., 3)` parent action.
        cap: Apply the no-overshoot rule.

    Returns:
        `(..., 3)` subgoal pose with the angle wrapped.
    """
    d = action * SUBGOAL_SCALE.to(action.device)
    if cap:
        err = torch.cat([goal[..., :2] - pose[..., :2], wrap(goal[..., 2:] - pose[..., 2:])], -1)
        toward = torch.sign(d) == torch.sign(err)
        d = torch.where(toward, torch.sign(d) * torch.minimum(d.abs(), err.abs()), d)
    out = pose + d
    return torch.cat([out[..., :2], wrap(out[..., 2:])], dim=-1)


def action_from_displacement(delta: torch.Tensor) -> torch.Tensor:
    """Parent action `(..., 3)` in `[-1, 1]` for a pose displacement (clipped)."""
    d = torch.cat([delta[..., :2], wrap(delta[..., 2:])], dim=-1)
    return (d / SUBGOAL_SCALE.to(d.device)).clamp(-1.0, 1.0)
