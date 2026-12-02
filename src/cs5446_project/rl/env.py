"""Fast Push-T environment for RL training, built on `sim.Simulator`.

It skips the gymnasium wrapper stack and the per-step coverage computation of
the evaluation env (about 4x faster). Coverage, the env's success criterion
(> 95%), is only computed when the T is near the goal. The dynamics are
identical to `make_env(contain_block=True)`.
"""

from __future__ import annotations

import numpy as np

from cs5446_project.commands import GOAL_POSE
from cs5446_project.env import make_env, wrap_angle
from cs5446_project.sim import Simulator

SUCCESS_COVERAGE = 0.95
_NEAR_PX, _NEAR_RAD = 40.0, 0.6  # only compute coverage inside this pose window


class TrainEnv:
    """Push-T with state vectors in, pusher targets out.

    Args:
        max_steps: Episode time limit in env steps.
        control_hz: Actions per second.
        contain_block: Keep the T inside the walls (see `env.ContainBlockWrapper`).

    Attributes:
        state: Current `state7` (`[agent xy, agent vel xy, block xy, block angle]`).
        t: Steps taken in the current episode.
    """

    def __init__(self, max_steps: int = 300, control_hz: int = 10, contain_block: bool = True):
        self._env = make_env(render_mode=None, contain_block=contain_block, control_hz=control_hz)
        self.sim = Simulator(self._env)
        self.max_steps = max_steps
        self.state = self.sim.state7()
        self.t = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Starts an episode from a random state (as gym-pusht) and returns `state7`."""
        self.sim.reset(seed=seed)
        self.t = 0
        self.state = self.sim.state7()
        return self.state

    def step(self, target: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        """Applies a pusher target.

        Args:
            target: Pusher target `[x, y]` in `[0, 512]^2`.

        Returns:
            `(state7, success, truncated)`: success is coverage > 95%; truncated
            is the time limit (never together with success).
        """
        self.sim.step(np.clip(target, 0.0, 512.0))
        self.t += 1
        self.state = self.sim.state7()
        success = self.success()
        return self.state, success, (not success) and self.t >= self.max_steps

    def success(self) -> bool:
        """Whether the T covers the goal by more than 95%."""
        bx, by, th = self.state[4:7]
        if (
            np.hypot(GOAL_POSE.x - bx, GOAL_POSE.y - by) > _NEAR_PX
            or abs(wrap_angle(GOAL_POSE.theta - th)) > _NEAR_RAD
        ):
            return False
        return self.sim.coverage() > SUCCESS_COVERAGE

    def close(self) -> None:
        """Releases the simulator."""
        self.sim.close()
        self._env.close()
