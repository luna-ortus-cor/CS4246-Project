"""Privileged simulator access: exact state snapshots and fast rollouts.

`Simulator` owns a *private* copy of the Push-T environment, so planning code
(CEM/MPC workers), dataset collection and dynamics-model evaluation can reset it
to any saved state and step it without touching the live env. This is
privileged information (the real physics engine), so anything built on it is an
oracle-style baseline, not a deployable policy.

Restoring a `SimState` is exact for positions and velocities. Replaying the same
actions from a restored state reproduces the original to ~2e-3 px, because
pymunk's cached contact impulses (warm starting) are not part of the state.

Attributes:
    STATE_DIM: Length of `SimState.to_array()`.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from pymunk import Vec2d

from cs5446_project.env import PHYSICS_HZ, ContainBlockWrapper, make_env

STATE_DIM = 10
_DT = 1.0 / PHYSICS_HZ


@dataclass(frozen=True)
class SimState:
    """Full physical state of the Push-T world.

    Attributes:
        agent_pos: Pusher position `(x, y)`.
        agent_vel: Pusher velocity `(vx, vy)`.
        block_pos: T body-origin position `(x, y)` (same as `block_pose[:2]`).
        block_angle: T angle in radians, unwrapped.
        block_vel: T velocity `(vx, vy)`.
        block_omega: T angular velocity.
    """

    agent_pos: tuple[float, float]
    agent_vel: tuple[float, float]
    block_pos: tuple[float, float]
    block_angle: float
    block_vel: tuple[float, float]
    block_omega: float

    @classmethod
    def from_env(cls, env: gym.Env) -> SimState:
        """Reads the exact state of a (possibly wrapped) Push-T env.

        Args:
            env: Environment from `make_env`, or the `Simulator`'s inner env.

        Returns:
            The current state.
        """
        u = env.unwrapped
        return cls(
            agent_pos=tuple(u.agent.position),
            agent_vel=tuple(u.agent.velocity),
            block_pos=tuple(u.block.position),
            block_angle=float(u.block.angle),
            block_vel=tuple(u.block.velocity),
            block_omega=float(u.block.angular_velocity),
        )

    @classmethod
    def from_array(cls, a) -> SimState:
        """Inverse of `to_array`."""
        a = np.asarray(a, dtype=float)
        return cls((a[0], a[1]), (a[2], a[3]), (a[4], a[5]), float(a[6]), (a[7], a[8]), float(a[9]))

    def to_array(self) -> np.ndarray:
        """Returns `[ax, ay, avx, avy, bx, by, theta, bvx, bvy, omega]`."""
        return np.array(
            [*self.agent_pos, *self.agent_vel, *self.block_pos, self.block_angle]
            + [*self.block_vel, self.block_omega],
            dtype=np.float64,
        )

    @property
    def block_pose(self) -> np.ndarray:
        """`(x, y, theta)` of the T."""
        return np.array([*self.block_pos, self.block_angle])

    def info(self) -> dict:
        """The subset of the env `info` dict that scripted controllers read."""
        return {"block_pose": self.block_pose, "pos_agent": np.array(self.agent_pos)}


@dataclass
class Rollout:
    """Result of simulating an action sequence.

    Attributes:
        block_poses: `(H, 3)` T pose after each action (theta unwrapped).
        agent_pos: `(H, 2)` pusher position after each action.
        contact: `(H,)` number of physics substeps (of `PHYSICS_HZ/control_hz`)
            with pusher-T contact during each action.
    """

    block_poses: np.ndarray
    agent_pos: np.ndarray
    contact: np.ndarray


class Simulator:
    """Private Push-T world with state restore and fast stepping.

    Args:
        env: The env whose settings (control rate, contained pusher) to copy.
            It is not modified or stepped.
    """

    def __init__(self, env: gym.Env):
        contain = _find_wrapper(env, ContainBlockWrapper)
        self.control_hz = int(env.unwrapped.control_hz)
        self.substeps = PHYSICS_HZ // self.control_hz
        self.env = make_env(
            render_mode=None,
            contain_block=contain is not None,
            control_hz=self.control_hz,
        )
        if contain is not None:
            _find_wrapper(self.env, ContainBlockWrapper).pusher_mass = contain.pusher_mass
        self._u = self.env.unwrapped
        self._contact_substeps = 0
        self.reset(seed=0)

    def reset(self, seed: int | None = None, state: np.ndarray | None = None) -> SimState:
        """Resets the private world to a random (or given) start state.

        Args:
            seed: Seed of the random start state, as in `env.reset(seed=...)`.
            state: Optional `[agent_x, agent_y, block_x, block_y, theta]` start
                state, as gym-pusht's `reset_to_state`.

        Returns:
            The state after the reset.
        """
        options = None if state is None else {"reset_to_state": list(state)}
        self.env.reset(seed=seed, options=options)
        # gym-pusht rebuilds the physics space on reset, so (re)install a handler
        # that counts pusher-T contacts only (the stock one counts every contact).
        handler = self._u.space.add_collision_handler(0, 0)
        handler.post_solve = self._on_contact
        return self.snapshot()

    def _on_contact(self, arbiter, space, data) -> None:
        bodies = {s.body for s in arbiter.shapes}
        if self._u.agent in bodies and self._u.block in bodies:
            self._contact_substeps += 1

    def snapshot(self) -> SimState:
        """Returns the private world's current state."""
        return SimState.from_env(self.env)

    def state7(self) -> np.ndarray:
        """Fast `[agent xy, agent vel xy, block xy, block angle]` (unwrapped angle)."""
        u = self._u
        return np.array(
            [*u.agent.position, *u.agent.velocity, *u.block.position, u.block.angle],
            dtype=np.float32,
        )

    def coverage(self) -> float:
        """Overlap of the T with the goal region in [0, 1] (the env's success metric)."""
        return float(self._u._get_coverage())

    def restore(self, state: SimState) -> None:
        """Puts the private world into `state`.

        Args:
            state: State from `snapshot` or `SimState.from_env` of the live env.
        """
        u = self._u
        block, agent = u.block, u.agent
        # Angle before position: setting the angle rotates about the centre of
        # gravity, which would move the body origin (gym-pusht's legacy order).
        block.angle = state.block_angle
        block.position = state.block_pos
        block.velocity = state.block_vel
        block.angular_velocity = state.block_omega
        agent.position = state.agent_pos
        agent.velocity = state.agent_vel
        u.space.reindex_shapes_for_body(block)
        u.space.reindex_shapes_for_body(agent)

    def step(self, action) -> int:
        """Applies one env action (held for `PHYSICS_HZ / control_hz` substeps).

        Args:
            action: Pusher target `[x, y]`.

        Returns:
            Number of substeps with pusher-T contact during the action.
        """
        u = self._u
        agent = u.agent
        k_p, k_v = u.k_p, u.k_v
        tx, ty = float(action[0]), float(action[1])
        self._contact_substeps = 0
        for _ in range(self.substeps):
            (px, py), (vx, vy) = agent.position, agent.velocity
            agent.velocity = Vec2d(
                vx + (k_p * (tx - px) - k_v * vx) * _DT, vy + (k_p * (ty - py) - k_v * vy) * _DT
            )
            u.space.step(_DT)
        return self._contact_substeps

    def rollout(self, state: SimState, actions: np.ndarray) -> Rollout:
        """Simulates `actions` from `state`.

        Args:
            state: Start state.
            actions: `(H, 2)` pusher targets.

        Returns:
            Block poses, pusher positions and contact counts after each action.
        """
        self.restore(state)
        block, agent = self._u.block, self._u.agent
        horizon = len(actions)
        poses, pusher = np.empty((horizon, 3)), np.empty((horizon, 2))
        contact = np.zeros(horizon, dtype=np.int32)
        for t in range(horizon):
            contact[t] = self.step(actions[t])
            poses[t] = (*block.position, block.angle)
            pusher[t] = agent.position
        return Rollout(poses, pusher, contact)

    def close(self) -> None:
        """Closes the private env."""
        self.env.close()


def _find_wrapper(env: gym.Env, cls: type):
    """Returns the wrapper of type `cls` in `env`'s wrapper chain, or None."""
    while env is not None:
        if isinstance(env, cls):
            return env
        env = getattr(env, "env", None)
    return None
