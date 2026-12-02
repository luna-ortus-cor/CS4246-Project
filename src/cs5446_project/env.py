"""Push-T environment construction and pose utilities.

Everything that touches gym-pusht directly lives here, so the rest of the
codebase only depends on `make_env` and the extra `info` keys added by
`PoseInfoWrapper`. `ContainBlockWrapper` fixes the T being pushable through
the arena walls. `RandomGoalWrapper` replaces the fixed goal pose with a random
one each episode. `HumanRenderObsWrapper` keeps image observations working
with a live window.

Attributes:
    ENV_ID: Gymnasium id of the underlying gym-pusht environment.
    POS_TOLERANCE: Max block-to-goal distance (pixels, 512x512 workspace) for
        `pose_success`.
    ANGLE_TOLERANCE: Max block-to-goal angle difference (radians) for
        `pose_success`.
    OBS_TYPES: Observation types supported by gym-pusht.
    IMAGE_OBS_TYPES: The observation types that include an RGB frame.
    PUSHER_MASS: Pusher mass used by `ContainBlockWrapper` (the T has mass 1).
    PHYSICS_HZ: gym-pusht's physics rate (fixed 0.01 s substeps).
    DEFAULT_CONTROL_HZ: gym-pusht's default number of actions per second.
    DEFAULT_GOAL_POSE: gym-pusht's fixed goal `(x, y, theta)`.
    GOAL_XY_RANGE: Range (pixels) random goal positions are drawn from; the
        same range gym-pusht uses for the T's start position.
    WALL_LO, WALL_HI: Coordinates (pixels) of the walls' inner faces, the
        same for x and y.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
import gymnasium as gym
import numpy as np
import pymunk

ENV_ID = "gym_pusht/PushT-v0"
OBS_TYPES = ("state", "pixels", "pixels_agent_pos", "environment_state_agent_pos")
IMAGE_OBS_TYPES = ("pixels", "pixels_agent_pos")
PHYSICS_HZ = 100
DEFAULT_CONTROL_HZ = 10

# Pose-based success thresholds (proposal: "final T-pose within a threshold of
# the target"). The env's own success criterion is coverage > 95%.
POS_TOLERANCE = 15.0
ANGLE_TOLERANCE = np.deg2rad(10.0)

# Lighter keeps the T inside the walls more strictly; heavier pushes more like
# the original infinite-mass pusher. At 5, wall overlap is rare, at most ~6 px
# and clears within ~0.2 s, while the T moves ~77% as far per push as with the
# original pusher.
PUSHER_MASS = 5.0

DEFAULT_GOAL_POSE = (256.0, 256.0, np.pi / 4)
GOAL_XY_RANGE = (100.0, 400.0)
WALL_LO, WALL_HI = 7.0, 504.0


def wrap_angle(theta: float) -> float:
    """Wraps an angle to [-pi, pi).

    Args:
        theta: Angle in radians.

    Returns:
        The equivalent angle in [-pi, pi).
    """
    return float((theta + np.pi) % (2 * np.pi) - np.pi)


@dataclass(frozen=True)
class Pose:
    """Planar pose of the T block.

    Attributes:
        x: Horizontal position in pixels.
        y: Vertical position in pixels (+y is down on screen).
        theta: Orientation in radians.
    """

    x: float
    y: float
    theta: float

    @classmethod
    def from_array(cls, arr) -> Pose:
        """Builds a pose from an `(x, y, theta)` sequence.

        Args:
            arr: Sequence or array whose first three entries are x, y, theta.

        Returns:
            The corresponding `Pose`.
        """
        return cls(float(arr[0]), float(arr[1]), float(arr[2]))

    def to_array(self) -> np.ndarray:
        """Returns the pose as a float64 array `[x, y, theta]`."""
        return np.array([self.x, self.y, self.theta], dtype=np.float64)

    def error_to(self, target: Pose) -> np.ndarray:
        """Computes the offset needed to go from this pose to `target`.

        Args:
            target: The pose to reach.

        Returns:
            Array `[dx, dy, dtheta]` with `dtheta` wrapped to [-pi, pi).
        """
        return np.array(
            [target.x - self.x, target.y - self.y, wrap_angle(target.theta - self.theta)]
        )


class PoseInfoWrapper(gym.Wrapper):
    """Adds pose-error and success fields to `info` on every reset/step.

    Keys added to `info`:
        block_pose, goal_pose: `(x, y, theta)` arrays, theta wrapped.
        pose_error: `goal - block` as `(dx, dy, dtheta)`.
        pos_error, angle_error: Scalar position (pixels) and angle (radians)
            distances to the goal.
        coverage: Overlap with the goal region in [0, 1].
        is_success: Env criterion (coverage > 95%).
        pose_success: Proposal criterion (within the position and angle
            tolerances).
        elapsed_steps: Env steps since the last reset.
        max_coverage: Highest `coverage` since the last reset.

    Args:
        env: The gym-pusht environment to wrap.
        pos_tolerance: Max position error (pixels) for `pose_success`.
        angle_tolerance: Max angle error (radians) for `pose_success`.
    """

    def __init__(
        self,
        env: gym.Env,
        pos_tolerance: float = POS_TOLERANCE,
        angle_tolerance: float = ANGLE_TOLERANCE,
    ):
        super().__init__(env)
        self.pos_tolerance = pos_tolerance
        self.angle_tolerance = angle_tolerance
        self._elapsed = 0
        self._max_coverage = 0.0

    @override
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._elapsed, self._max_coverage = 0, 0.0
        return obs, self._augment(info)

    @override
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._elapsed += 1
        return obs, reward, terminated, truncated, self._augment(info)

    def _augment(self, info: dict) -> dict:
        # gym-pusht reuses the same dict across reset/step, so copy it.
        info = dict(info)
        block = Pose.from_array(info["block_pose"])
        block = Pose(block.x, block.y, wrap_angle(block.theta))
        goal = Pose.from_array(info["goal_pose"])
        err = block.error_to(goal)
        pos_error = float(np.hypot(err[0], err[1]))
        angle_error = abs(float(err[2]))

        info["block_pose"] = block.to_array()
        info["goal_pose"] = goal.to_array()
        info["pose_error"] = err
        info["pos_error"] = pos_error
        info["angle_error"] = angle_error
        info.setdefault("coverage", float(self.env.unwrapped._get_coverage()))
        self._max_coverage = max(self._max_coverage, float(info["coverage"]))
        info["elapsed_steps"] = self._elapsed
        info["max_coverage"] = self._max_coverage
        info["pose_success"] = (
            pos_error <= self.pos_tolerance and angle_error <= self.angle_tolerance
        )
        return info


def _undamped_velocity(body: pymunk.Body, gravity, damping: float, dt: float) -> None:
    # gym-pusht sets space damping to 0 (bodies lose all velocity every
    # substep), which makes the T quasi-static. The pusher must keep its
    # velocity so the PD controller drives it as before.
    pymunk.Body.update_velocity(body, (0.0, 0.0), 1.0, dt)


class ContainBlockWrapper(gym.Wrapper):
    """Stops the pusher from forcing the T through the arena walls.

    gym-pusht's pusher is a kinematic body: its velocity is set directly and
    contacts cannot slow it down. When the T is caught between the pusher and
    a wall, the solver cannot stop the pusher, so the T is pushed into and
    through the 2 px wall. This wrapper makes the pusher a dynamic body with
    finite mass and no rotation, so the wall stops the T and the T stops the
    pusher. The PD controller and the rest of the physics are unchanged, but
    pushing differs somewhat from the original (see `PUSHER_MASS`).

    Args:
        env: The gym-pusht environment to wrap.
        pusher_mass: Mass of the pusher; the T has mass 1.
    """

    def __init__(self, env: gym.Env, pusher_mass: float = PUSHER_MASS):
        super().__init__(env)
        self.pusher_mass = pusher_mass

    @override
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # gym-pusht rebuilds the physics space on every reset.
        pusher = self.env.unwrapped.agent
        pusher.body_type = pymunk.Body.DYNAMIC
        pusher.mass = self.pusher_mass
        pusher.moment = float("inf")  # the original pusher never rotates
        pusher.velocity_func = _undamped_velocity
        return obs, info


def wall_clearance(unwrapped_env, pose) -> float:
    """Distance from the T at `pose` to the nearest wall.

    Args:
        unwrapped_env: The raw gym-pusht env (`env.unwrapped`), for the T's shape.
        pose: T pose `(x, y, theta)`.

    Returns:
        Smallest distance (pixels) from a corner of the T to a wall's inner
        face; negative if the T sticks into a wall.
    """
    body = unwrapped_env.get_goal_pose_body(np.asarray(pose, dtype=np.float64))
    pts = np.array(
        [body.local_to_world(v) for s in unwrapped_env.block.shapes for v in s.get_vertices()]
    )
    return float(min(pts.min() - WALL_LO, WALL_HI - pts.max()))


def _goal_inside_arena(unwrapped_env, margin: float = 10.0) -> bool:
    # Measured from the arena's edges (0 and 512), not the walls (7 and 504).
    goal = unwrapped_env.get_goal_pose_body(unwrapped_env.goal_pose)
    pts = np.array(
        [goal.local_to_world(v) for s in unwrapped_env.block.shapes for v in s.get_vertices()]
    )
    return bool(np.all((pts >= margin) & (pts <= 512 - margin)))


class RandomGoalWrapper(gym.Wrapper):
    """Draws a new goal pose (position and rotation) on every reset.

    gym-pusht reads `goal_pose` for coverage, success, `info` and the drawn
    goal outline, so setting it after the reset changes all of them. The goal
    is drawn from the env's seeded RNG, so a given seed always gives the same
    T start and goal. Goals that stick out of the arena (unreachable) or that
    the T already covers (an instant success) are redrawn.

    Pass `options={"goal_pose": (x, y, theta)}` to `reset` to set the goal
    explicitly.

    Args:
        env: The raw gym-pusht environment (innermost wrapper).
        xy_range: Range of the goal's x and y, in pixels.
    """

    def __init__(self, env: gym.Env, xy_range: tuple[float, float] = GOAL_XY_RANGE):
        super().__init__(env)
        self.xy_range = xy_range

    @override
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.env.unwrapped
        fixed = (kwargs.get("options") or {}).get("goal_pose")
        for _ in range(100):
            if fixed is not None:
                u.goal_pose = np.array(fixed, dtype=np.float64)
                break
            low, high = self.xy_range
            u.goal_pose = np.array(
                [*u.np_random.uniform(low, high, size=2), u.np_random.uniform(-np.pi, np.pi)]
            )
            if _goal_inside_arena(u) and u._get_coverage() <= u.success_threshold:
                break
        info = dict(info)
        info["goal_pose"] = u.goal_pose
        # gym-pusht drew any image observation before the goal changed.
        return _observe(u), info


def _observe(unwrapped_env):
    """Builds gym-pusht's observation of the current state.

    Unlike gym-pusht's `get_obs`, this also returns image observations in
    `render_mode="human"`, where gym-pusht's renderer draws to the window and
    returns None.
    """
    u = unwrapped_env
    if u.obs_type not in IMAGE_OBS_TYPES or u.render_mode != "human":
        return u.get_obs()
    pixels = u._get_img(u._draw(), width=u.observation_width, height=u.observation_height)
    if u.obs_type == "pixels":
        return pixels
    return {"pixels": pixels, "agent_pos": np.array(u.agent.position)}


class HumanRenderObsWrapper(gym.Wrapper):
    """Gives image observations in `render_mode="human"` (see `_observe`).

    Args:
        env: The raw gym-pusht environment (innermost wrapper).
    """

    @override
    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return _observe(self.env.unwrapped), info

    @override
    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return _observe(self.env.unwrapped), reward, terminated, truncated, info


def make_env(
    obs_type: str = "state",
    render_mode: str | None = "rgb_array",
    max_episode_steps: int | None = None,
    contain_block: bool = True,
    control_hz: int = DEFAULT_CONTROL_HZ,
    random_goal: bool = False,
    image_size: int | None = None,
    **env_kwargs,
) -> gym.Env:
    """Creates a Push-T env with pose info attached.

    Args:
        obs_type: One of "state" (agent xy, block xy, block angle), "pixels",
            "pixels_agent_pos" or "environment_state_agent_pos".
        render_mode: "rgb_array" for frames/videos, "human" for a live window.
        max_episode_steps: Overrides the default 300-step limit if given. The
            limit counts actions, so it lasts `max_episode_steps / control_hz`
            simulated seconds.
        contain_block: Whether to apply `ContainBlockWrapper` so the T cannot
            be pushed through the walls. Set False for the original gym-pusht
            dynamics, e.g. to compare against published Push-T results.
        control_hz: Actions per second. Each action is held for
            `PHYSICS_HZ / control_hz` physics substeps, so it must divide
            `PHYSICS_HZ` (1, 2, 4, 5, 10, 20, 25, 50 or 100). Published Push-T
            results use 10.
        random_goal: Whether to apply `RandomGoalWrapper` so each episode has
            a random goal pose instead of gym-pusht's fixed one.
        image_size: Side (pixels) of image observations; None keeps
            gym-pusht's 96. 512 is one image pixel per arena pixel.
        **env_kwargs: Extra keyword arguments forwarded to the gym-pusht env.

    Returns:
        The environment wrapped in `PoseInfoWrapper` (plus `ContainBlockWrapper`
        if `contain_block`, `RandomGoalWrapper` if `random_goal` and
        `HumanRenderObsWrapper` for image observations with a live window).

    Raises:
        ValueError: If `obs_type` is not one of `OBS_TYPES`, or `control_hz`
            does not divide `PHYSICS_HZ`.
    """
    # gym-pusht does not reject unknown obs types itself.
    if obs_type not in OBS_TYPES:
        raise ValueError(f"obs_type must be one of {OBS_TYPES}, got {obs_type!r}")
    # gym-pusht truncates the substep count, so e.g. 30 Hz would silently run at 33.3 Hz.
    if control_hz < 1 or PHYSICS_HZ % control_hz:
        raise ValueError(f"control_hz must divide {PHYSICS_HZ}, got {control_hz}")
    kwargs = {}
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    if image_size is not None:
        kwargs["observation_width"] = kwargs["observation_height"] = image_size
    # The passive checker only warns that gym-pusht reuses its info dict, which
    # PoseInfoWrapper already handles by copying.
    env = gym.make(
        ENV_ID,
        obs_type=obs_type,
        render_mode=render_mode,
        disable_env_checker=True,
        **kwargs,
        **env_kwargs,
    )
    unwrapped = env.unwrapped
    unwrapped.control_hz = control_hz
    # render_fps is the real-time playback rate (one frame per action), used by
    # rollout pacing and GIF export. gym-pusht's window clock ticks at
    # render_fps * substeps, which this keeps at PHYSICS_HZ. Set on the
    # instance: gym-pusht's metadata dict is shared by the class.
    unwrapped.metadata = {**unwrapped.metadata, "render_fps": control_hz}
    if obs_type in IMAGE_OBS_TYPES and render_mode == "human":
        env = HumanRenderObsWrapper(env)
    if random_goal:
        env = RandomGoalWrapper(env)
    if contain_block:
        env = ContainBlockWrapper(env)
    return PoseInfoWrapper(env)
