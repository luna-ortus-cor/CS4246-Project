"""Macro-command interface between planners and workers (frozen: commands-v1).

A planner picks a `MacroCommand`, made of two choices: a `Direction` to move
the T (8 compass directions, or none) and a `Rotation` (clockwise,
counter-clockwise, or none). `subgoal_for` turns it into a target T pose,
`command_done` decides when the worker has finished it, and the planner is
asked again after at most `STEPS_PER_COMMAND` env steps.

The design was chosen by running the greedy oracle planner with a scripted
worker on candidate interfaces: this one reaches ~97% success (contained
physics) in ~130 env steps and ~13 decisions per episode. One-axis-at-a-time
commands, fixed (uncapped) step sizes and smaller vocabularies all did much
worse (numbers in the README).

Frozen spec (changing any of it needs team agreement and a version bump):

- Commands: `Direction` x `Rotation`, minus "no move and no turn": 26 commands.
- Size: up to `TRANSLATE_STEP` px along the direction (diagonals split it
  between x and y) and up to `ROTATE_STEP` of rotation. Each component of the
  move is capped at the remaining error to the goal on that component, so a
  command never overshoots the goal.
- Frame: translations move the T's body origin (`block_pose[:2]`, the
  top-centre of the crossbar) and rotations turn about it.
- Done: the commanded components within `DONE_TIGHT`, the others within
  `DONE_LOOSE` (see `command_done`).
- Re-plan: when the command is done, or after `STEPS_PER_COMMAND` env steps.

Conventions: +x is right and +y is **down** on screen, and +theta is
**clockwise** on screen. "down" therefore means +y, and `Rotation.CW` +theta.

Attributes:
    VERSION: Interface version; bump it on any change to the spec.
    TRANSLATE_STEP: Max translation per command, in pixels.
    ROTATE_STEP: Max rotation per command, in radians.
    DONE_TIGHT: `(pixels, radians)` tolerance on the commanded components.
    DONE_LOOSE: `(pixels, radians)` tolerance on the other components.
    STEPS_PER_COMMAND: Env-step budget per command before re-planning.
    GOAL_POSE: gym-pusht's fixed goal pose, the default for `subgoal_for`.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from cs5446_project.env import Pose, wrap_angle

VERSION = "commands-v1"
TRANSLATE_STEP = 60.0
ROTATE_STEP = float(np.deg2rad(30.0))
DONE_TIGHT = (5.0, float(np.deg2rad(3.0)))
DONE_LOOSE = (15.0, float(np.deg2rad(10.0)))
STEPS_PER_COMMAND = 30
GOAL_POSE = Pose(256.0, 256.0, float(np.pi / 4))

_D = 1 / np.sqrt(2)


class Direction(Enum):
    """Where to move the T, as seen on screen (+y is down)."""

    NONE = "none"
    RIGHT = "right"
    DOWN_RIGHT = "down-right"
    DOWN = "down"
    DOWN_LEFT = "down-left"
    LEFT = "left"
    UP_LEFT = "up-left"
    UP = "up"
    UP_RIGHT = "up-right"

    @property
    def unit(self) -> np.ndarray:
        """Unit vector `(dx, dy)` in env coordinates; zero for `NONE`."""
        return np.array(_UNITS[self])


_UNITS = {
    Direction.NONE: (0.0, 0.0),
    Direction.RIGHT: (1.0, 0.0),
    Direction.DOWN_RIGHT: (_D, _D),
    Direction.DOWN: (0.0, 1.0),
    Direction.DOWN_LEFT: (-_D, _D),
    Direction.LEFT: (-1.0, 0.0),
    Direction.UP_LEFT: (-_D, -_D),
    Direction.UP: (0.0, -1.0),
    Direction.UP_RIGHT: (_D, -_D),
}


class Rotation(Enum):
    """How to turn the T, as seen on screen (clockwise is +theta)."""

    CCW = "counterclockwise"
    NONE = "none"
    CW = "clockwise"

    @property
    def sign(self) -> int:
        """-1, 0 or +1: the sign of the theta change."""
        return {Rotation.CCW: -1, Rotation.NONE: 0, Rotation.CW: 1}[self]


def _value(direction: Direction, rotation: Rotation) -> str:
    return f"{direction.value}/{rotation.value}"


class MacroCommand(Enum):
    """The 26 commands a planner can issue: a `Direction` plus a `Rotation`.

    Values are `"<direction>/<rotation>"`, e.g. `"down-right/clockwise"`.
    Members are ordered by direction (right, then clockwise around to
    up-right), each with CCW / no / CW rotation, then the two pure rotations.
    That order defines `index`, so keep it fixed.

    The six names from the provisional vocabulary are kept as aliases
    (`TRANSLATE_POS_X` is `RIGHT`, `ROTATE_POS` is `CW`, ...); they now use the
    v1 step sizes and capping.
    """

    RIGHT_CCW = _value(Direction.RIGHT, Rotation.CCW)
    RIGHT = _value(Direction.RIGHT, Rotation.NONE)
    RIGHT_CW = _value(Direction.RIGHT, Rotation.CW)
    DOWN_RIGHT_CCW = _value(Direction.DOWN_RIGHT, Rotation.CCW)
    DOWN_RIGHT = _value(Direction.DOWN_RIGHT, Rotation.NONE)
    DOWN_RIGHT_CW = _value(Direction.DOWN_RIGHT, Rotation.CW)
    DOWN_CCW = _value(Direction.DOWN, Rotation.CCW)
    DOWN = _value(Direction.DOWN, Rotation.NONE)
    DOWN_CW = _value(Direction.DOWN, Rotation.CW)
    DOWN_LEFT_CCW = _value(Direction.DOWN_LEFT, Rotation.CCW)
    DOWN_LEFT = _value(Direction.DOWN_LEFT, Rotation.NONE)
    DOWN_LEFT_CW = _value(Direction.DOWN_LEFT, Rotation.CW)
    LEFT_CCW = _value(Direction.LEFT, Rotation.CCW)
    LEFT = _value(Direction.LEFT, Rotation.NONE)
    LEFT_CW = _value(Direction.LEFT, Rotation.CW)
    UP_LEFT_CCW = _value(Direction.UP_LEFT, Rotation.CCW)
    UP_LEFT = _value(Direction.UP_LEFT, Rotation.NONE)
    UP_LEFT_CW = _value(Direction.UP_LEFT, Rotation.CW)
    UP_CCW = _value(Direction.UP, Rotation.CCW)
    UP = _value(Direction.UP, Rotation.NONE)
    UP_CW = _value(Direction.UP, Rotation.CW)
    UP_RIGHT_CCW = _value(Direction.UP_RIGHT, Rotation.CCW)
    UP_RIGHT = _value(Direction.UP_RIGHT, Rotation.NONE)
    UP_RIGHT_CW = _value(Direction.UP_RIGHT, Rotation.CW)
    CW = _value(Direction.NONE, Rotation.CW)
    CCW = _value(Direction.NONE, Rotation.CCW)

    # Aliases for the provisional six-command vocabulary.
    TRANSLATE_POS_X = _value(Direction.RIGHT, Rotation.NONE)
    TRANSLATE_NEG_X = _value(Direction.LEFT, Rotation.NONE)
    TRANSLATE_POS_Y = _value(Direction.DOWN, Rotation.NONE)
    TRANSLATE_NEG_Y = _value(Direction.UP, Rotation.NONE)
    ROTATE_POS = _value(Direction.NONE, Rotation.CW)
    ROTATE_NEG = _value(Direction.NONE, Rotation.CCW)

    @property
    def direction(self) -> Direction:
        """Where the command moves the T."""
        return Direction(self.value.split("/")[0])

    @property
    def rotation(self) -> Rotation:
        """How the command turns the T."""
        return Rotation(self.value.split("/")[1])

    @property
    def delta(self) -> np.ndarray:
        """Nominal (uncapped) change `(dx, dy, dtheta)` in pixels and radians."""
        dxy = TRANSLATE_STEP * self.direction.unit
        return np.array([dxy[0], dxy[1], self.rotation.sign * ROTATE_STEP])

    @property
    def index(self) -> int:
        """Integer id in `[0, 26)`, handy for discrete-action networks and logging."""
        return list(MacroCommand).index(self)

    @classmethod
    def from_index(cls, i: int) -> MacroCommand:
        """Looks up a command by its integer id.

        Args:
            i: Index in declaration order, as returned by `index`.

        Returns:
            The command with that index.
        """
        return list(cls)[i]

    @classmethod
    def from_fields(cls, direction: Direction | str, rotation: Rotation | str) -> MacroCommand:
        """Builds a command from its two parts, e.g. from an LLM's JSON reply.

        Args:
            direction: A `Direction` or its value, e.g. `"down-right"`.
            rotation: A `Rotation` or its value, e.g. `"clockwise"`.

        Returns:
            The matching command.

        Raises:
            ValueError: If a field is unknown, or both are "none".
        """
        d, r = Direction(direction), Rotation(rotation)
        if d is Direction.NONE and r is Rotation.NONE:
            raise ValueError("a command must move or turn the T (both fields are 'none')")
        return cls(_value(d, r))

    def describe(self) -> str:
        """Plain-English description, e.g. for LLM prompts and logs."""
        turn = f"rotate {self.rotation.value} by up to {np.degrees(ROTATE_STEP):.0f} deg"
        if self.direction is Direction.NONE:
            return turn.capitalize() + " without moving"
        move = f"Move {self.direction.value} by up to {TRANSLATE_STEP:.0f} px"
        return move if self.rotation is Rotation.NONE else f"{move} and {turn}"


def vocabulary_text() -> str:
    """The whole command set as text, one line per command, for prompts and docs."""
    return "\n".join(f"{c.value}: {c.describe()}" for c in MacroCommand)


def subgoal_for(command: MacroCommand, pose: Pose, goal: Pose = GOAL_POSE) -> Pose:
    """Computes the target pose for `command` issued at `pose`.

    Each component of the command's `delta` that points toward the goal is
    capped at the remaining error on that component, so the subgoal never
    overshoots the goal. Components pointing away from the goal are kept.

    Args:
        command: The command to apply.
        pose: Current block pose.
        goal: Goal pose (gym-pusht's is fixed; pass `info["goal_pose"]`).

    Returns:
        The subgoal pose, with theta wrapped to [-pi, pi).
    """
    d = command.delta
    err = pose.error_to(goal)
    toward = np.sign(d) == np.sign(err)
    d = np.where(toward, np.sign(d) * np.minimum(np.abs(d), np.abs(err)), d)
    return Pose(float(pose.x + d[0]), float(pose.y + d[1]), wrap_angle(pose.theta + d[2]))


def command_done(command: MacroCommand, pose: Pose, subgoal: Pose) -> bool:
    """Whether the T has reached `command`'s subgoal well enough to re-plan.

    Translation: the error along the command's direction must be within
    `DONE_TIGHT[0]` and the error across it within `DONE_LOOSE[0]` (for a
    pure rotation, the whole position error within `DONE_LOOSE[0]`).
    Rotation: within `DONE_TIGHT[1]` if the command rotates, else within
    `DONE_LOOSE[1]`.

    Args:
        command: The command being executed.
        pose: Current block pose.
        subgoal: The command's subgoal, from `subgoal_for`.

    Returns:
        True when the planner should issue the next command.
    """
    e = pose.error_to(subgoal)
    if command.direction is Direction.NONE:
        pos_ok = np.hypot(e[0], e[1]) <= DONE_LOOSE[0]
    else:
        u = command.direction.unit
        along, across = abs(e[0] * u[0] + e[1] * u[1]), abs(e[0] * u[1] - e[1] * u[0])
        pos_ok = along <= DONE_TIGHT[0] and across <= DONE_LOOSE[0]
    ang_tol = DONE_LOOSE[1] if command.rotation is Rotation.NONE else DONE_TIGHT[1]
    return bool(pos_ok and abs(e[2]) <= ang_tol)
