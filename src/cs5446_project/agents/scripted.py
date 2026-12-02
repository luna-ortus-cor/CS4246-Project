"""Scripted geometric pushing controller (no learning).

`PushController` moves the T toward any target pose:

1. Desired motion: offset from the T's centre to the target's centre, plus
   the remaining rotation, expressed in the T's frame.
2. Contact choice: candidate points along the T's edges are scored by how the
   T would move if pushed there. Contacts are frictionless, so a push acts
   along the edge's inward normal, translating the T along it and rotating it
   by the torque about the centre of gravity. The best-aligned contact wins,
   with some hysteresis so the controller doesn't dither between contacts.
3. Approach: the pusher travels around the T (shortest path on a visibility
   graph of the T's outline, inflated by the pusher radius) to a point
   outside the chosen edge, then moves in along the normal.
4. Push: the pusher target leads the contact point along the normal, with a
   step proportional to the remaining error.

`ScriptedAgent` targets the goal pose directly; `ScriptedWorker` targets a
macro-command's subgoal, for use in `HierarchicalAgent`.
"""

from __future__ import annotations

from typing import Any, override

import gymnasium as gym
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from cs5446_project.agents.base import Agent, Worker
from cs5446_project.commands import MacroCommand
from cs5446_project.env import Pose, wrap_angle
from cs5446_project.registry import register_agent, register_worker

# T geometry in its body frame (from gym-pusht), plus physical constants.
T_OUTLINE = np.array(
    [(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)],
    dtype=float,
)
T_COG = np.array([0.0, 45.0])
T_INERTIA = 3000.0  # moment of inertia; the T has mass 1
PUSHER_RADIUS = 15.0
# Pusher centre limits: inside the walls (inner faces at 7 and 504) with margin.
ARENA_LO, ARENA_HI = 7.0 + PUSHER_RADIUS + 3.0, 504.0 - PUSHER_RADIUS - 3.0

_T_POLY = Polygon(T_OUTLINE)


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _inside_arena(points: np.ndarray) -> np.ndarray:
    return np.all((points > ARENA_LO) & (points < ARENA_HI), axis=-1)


def _contact_candidates(spacing: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Samples contact points and inward normals along the T's edges (body frame).

    Points where the pusher can't touch the edge without overlapping another
    part of the T (e.g. deep in the concave corners) are dropped.
    """
    points, normals = [], []
    for a, b in zip(T_OUTLINE, np.roll(T_OUTLINE, -1, axis=0)):
        length = np.linalg.norm(b - a)
        tangent = (b - a) / length
        normal = np.array([-tangent[1], tangent[0]])
        if not _T_POLY.contains(Point(*((a + b) / 2 + normal))):
            normal = -normal
        for s in np.arange(spacing / 2, length, spacing):
            p = a + tangent * s
            if _T_POLY.distance(Point(*(p - normal * (PUSHER_RADIUS + 2)))) >= PUSHER_RADIUS + 1.5:
                points.append(p)
                normals.append(normal)
    return np.array(points), np.array(normals)


_CAND_P, _CAND_N = _contact_candidates()
_r = _CAND_P - T_COG
_CAND_SPIN = (_r[:, 0] * _CAND_N[:, 1] - _r[:, 1] * _CAND_N[:, 0]) / T_INERTIA  # rad per unit push
# Candidates within 15 px of each other on the same edge, banned together.
_NEIGHBOURS = [
    np.flatnonzero(
        (np.linalg.norm(_CAND_P - p, axis=1) < 15.0) & np.all(np.isclose(_CAND_N, n), axis=1)
    )
    for p, n in zip(_CAND_P, _CAND_N)
]


class PushController:
    """Pushes the T toward a target pose with a scripted contact strategy.

    Args:
        lever: Length (pixels) that converts rotation error to distance when
            weighing rotation against translation.
        gap: Clearance (pixels) between pusher and edge before pushing.
        approach: Distance (pixels) from the edge at which the pusher lines up
            with the push direction.
        keep_margin: Score margin for sticking with the current contact.
        gain: Push step per unit of remaining error.
        max_step: Largest push step (pixels) per env step.
    """

    def __init__(
        self,
        lever: float = 60.0,
        gap: float = 10.0,
        approach: float = 45.0,
        keep_margin: float = 0.15,
        gain: float = 0.6,
        max_step: float = 25.0,
    ):
        self.lever = lever
        self.gap = gap
        self.approach = approach
        self.keep_margin = keep_margin
        self.gain = gain
        self.max_step = max_step
        motion = np.column_stack([_CAND_N, lever * _CAND_SPIN])
        self._motion = motion / np.linalg.norm(motion, axis=1, keepdims=True)
        self.reset()

    def reset(self) -> None:
        """Clears per-episode state."""
        self.contact: int | None = None
        self._banned: dict[int, int] = {}
        self._still_steps = 0
        self._last_pusher: np.ndarray | None = None

    def act(self, info: dict, target: Pose) -> np.ndarray:
        """Chooses the pusher target for this step.

        Args:
            info: Env info dict (needs `block_pose` and `pos_agent`).
            target: Pose to move the T toward.

        Returns:
            Pusher target position `[x, y]`.
        """
        bx, by, theta = info["block_pose"]
        rot = _rotation(theta)
        block_pos = np.array([bx, by])
        pusher = np.asarray(info["pos_agent"], dtype=float)

        cog = block_pos + rot @ T_COG
        target_cog = np.array([target.x, target.y]) + _rotation(target.theta) @ T_COG
        err = np.array(
            [*(rot.T @ (target_cog - cog)), self.lever * wrap_angle(target.theta - theta)]
        )
        scores = self._motion @ err / (np.linalg.norm(err) + 1e-9)

        self._update_stuck(pusher)
        pre_push = block_pos + (rot @ (_CAND_P - _CAND_N * (PUSHER_RADIUS + self.gap)).T).T
        feasible = _inside_arena(pre_push)
        feasible[list(self._banned)] = False
        ranked = np.where(feasible, scores, -np.inf)

        if self.contact is not None and self._still_steps >= 10:
            self._ban(self.contact)  # stalled while approaching
            ranked[list(self._banned)] = -np.inf
            self.contact = None

        if self.contact is not None:
            k = self.contact
            in_contact = self._at_contact(k, block_pos, rot, pusher)
            if ranked[k] > 0 and ranked[k] >= ranked.max() - self.keep_margin:
                if in_contact:
                    return self._push(k, block_pos, rot, err)
                waypoint = self._approach(k, block_pos, rot, pusher)
                if waypoint is not None:
                    return waypoint
                self._ban(k)
                ranked[list(self._banned)] = -np.inf
            self.contact = None

        for k in np.argsort(-ranked)[:20]:
            if ranked[k] == -np.inf:
                break
            waypoint = self._approach(int(k), block_pos, rot, pusher)
            if waypoint is not None:
                self.contact = int(k)
                return waypoint
            self._ban(int(k))
        return pusher  # nothing reachable this step

    def _update_stuck(self, pusher: np.ndarray) -> None:
        moved = self._last_pusher is None or np.linalg.norm(pusher - self._last_pusher) >= 0.5
        self._still_steps = 0 if moved else self._still_steps + 1
        self._last_pusher = pusher
        self._banned = {k: t - 1 for k, t in self._banned.items() if t > 1}

    def _ban(self, k: int, steps: int = 30) -> None:
        for j in _NEIGHBOURS[k]:
            self._banned[int(j)] = steps
        self._still_steps = 0

    @staticmethod
    def _contact_point(k: int, block_pos: np.ndarray, rot: np.ndarray):
        p = block_pos + rot @ _CAND_P[k]
        n = rot @ _CAND_N[k]
        return p, n, p - n * PUSHER_RADIUS  # point, inward normal, pusher centre at contact

    def _at_contact(self, k: int, block_pos, rot, pusher) -> bool:
        _, _, at = self._contact_point(k, block_pos, rot)
        return bool(np.linalg.norm(pusher - at) < 8.0)

    def _push(self, k: int, block_pos, rot, err: np.ndarray) -> np.ndarray:
        _, n, at = self._contact_point(k, block_pos, rot)
        step = np.clip(self.gain * np.linalg.norm(err), 3.0, self.max_step)
        return at + n * step

    def _approach(self, k: int, block_pos, rot, pusher) -> np.ndarray | None:
        """Next pusher target on the way to contact `k`, or None if unreachable."""
        p, n, at = self._contact_point(k, block_pos, rot)
        # Line-up point outside the edge, pulled in if it would be past a wall.
        line_up = None
        for d in np.linspace(self.approach, self.gap, 8):
            candidate = p - n * (PUSHER_RADIUS + d)
            if _inside_arena(candidate):
                line_up = candidate
                break
        if line_up is None:
            return None
        if LineString([line_up, at]).distance(Point(*pusher)) < 6.0:
            return at + n * 2.0  # lined up: move in to touch the edge

        block = Polygon(block_pos + (rot @ T_OUTLINE.T).T)
        if block.distance(Point(*pusher)) < PUSHER_RADIUS + 1.0:
            # Touching the T somewhere else: back away from it first.
            boundary = block.exterior
            nearest = np.array(boundary.interpolate(boundary.project(Point(*pusher))).coords[0])
            away = pusher - nearest
            return pusher + 15.0 * away / (np.linalg.norm(away) + 1e-9)
        return _first_waypoint(pusher, line_up, block)


def _first_waypoint(start: np.ndarray, goal: np.ndarray, block: Polygon) -> np.ndarray | None:
    """First waypoint of the shortest pusher path from `start` to `goal` around the T.

    Uses a visibility graph over the corners of the T's outline inflated by
    the pusher radius, skipping corners outside the arena.

    Args:
        start: Pusher position.
        goal: Destination.
        block: The T's outline in world coordinates.

    Returns:
        The first point to head for, or None if `goal` is unreachable.
    """
    obstacle = block.buffer(PUSHER_RADIUS + 1.0, join_style=2)
    # Leaving from near the T is allowed to graze it slightly.
    start_obstacle = block.buffer(PUSHER_RADIUS - 4.0, join_style=2)
    corners = np.array(block.buffer(PUSHER_RADIUS + 4.0, join_style=2).exterior.coords[:-1])
    nodes = [start, goal, *corners[_inside_arena(corners)]]

    def visible(i: int, j: int) -> bool:
        blocker = start_obstacle if 0 in (i, j) else obstacle
        return not LineString([nodes[i], nodes[j]]).intersects(blocker)

    # Dijkstra; the graph has at most ~10 nodes.
    n = len(nodes)
    dist = np.full(n, np.inf)
    dist[0] = 0.0
    prev = [-1] * n
    done = [False] * n
    for _ in range(n):
        u = min((i for i in range(n) if not done[i]), key=lambda i: dist[i])
        if dist[u] == np.inf or u == 1:
            break
        done[u] = True
        for v in range(n):
            if not done[v] and visible(u, v):
                d = dist[u] + np.linalg.norm(nodes[u] - nodes[v])
                if d < dist[v]:
                    dist[v], prev[v] = d, u
    if dist[1] == np.inf:
        return None
    v = 1
    while prev[v] != 0:
        v = prev[v]
    return np.clip(nodes[v], ARENA_LO, ARENA_HI)


@register_agent("scripted")
class ScriptedAgent(Agent):
    """Flat scripted baseline that pushes the T straight to the goal pose.

    Args:
        observation_space: The env's observation space.
        action_space: The env's action space.
        **controller_kwargs: Passed to `PushController`.
    """

    def __init__(self, observation_space: gym.Space, action_space: gym.Space, **controller_kwargs):
        super().__init__(observation_space, action_space)
        self.controller = PushController(**controller_kwargs)

    @override
    def reset(self, seed: int | None = None) -> None:
        self.controller.reset()

    @override
    def act(self, obs: Any, info: dict) -> np.ndarray:
        target = self.controller.act(info, Pose.from_array(info["goal_pose"]))
        return np.clip(target, self.action_space.low, self.action_space.high).astype(
            self.action_space.dtype
        )


@register_worker("scripted")
class ScriptedWorker(Worker):
    """Worker that executes a macro-command by pushing the T to its subgoal.

    Args:
        action_space: The env's action space.
        pos_tolerance: Distance (pixels) to the subgoal that counts as done.
        angle_tolerance: Angle difference (radians) to the subgoal that counts
            as done.
        **controller_kwargs: Passed to `PushController`.
    """

    def __init__(
        self,
        action_space: gym.Space,
        pos_tolerance: float = 5.0,
        angle_tolerance: float = np.deg2rad(3.0),
        **controller_kwargs,
    ):
        super().__init__(action_space)
        self.pos_tolerance = pos_tolerance
        self.angle_tolerance = angle_tolerance
        self.controller = PushController(**controller_kwargs)

    @override
    def reset(self, seed: int | None = None) -> None:
        self.controller.reset()

    @override
    def act(self, obs: Any, info: dict, command: MacroCommand, subgoal: Pose) -> np.ndarray:
        target = self.controller.act(info, subgoal)
        return np.clip(target, self.action_space.low, self.action_space.high).astype(
            self.action_space.dtype
        )

    @override
    def is_done(self, obs: Any, info: dict, command: MacroCommand, subgoal: Pose) -> bool:
        err = Pose.from_array(info["block_pose"]).error_to(subgoal)
        return bool(
            np.hypot(err[0], err[1]) <= self.pos_tolerance and abs(err[2]) <= self.angle_tolerance
        )
