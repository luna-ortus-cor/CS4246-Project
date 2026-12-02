"""Training task for the flat (single-network) PPO baseline.

One policy maps the state and goal straight to a pusher action every env
step, for the whole Push-T episode: no planner, no macro-commands. It is the
comparison point for the hierarchical agent (planner + worker), so it gets
the same task reward as the planner, per env step instead of per decision,
plus the worker's pusher-to-T approach shaping, so neither side has an
exploration aid the other lacks:

    r = -TIME_PENALTY                                   # time spent
        + SHAPING * (phi(s') - phi(s))                  # T moved toward the goal
        + APPROACH * (gap - gap') / GAP_SCALE           # pusher moved toward the T
        + GOAL_REWARD * [goal reached]                  # success (episode ends)
        + TIMEOUT_REWARD * best_coverage * [time ran out]

with `phi` the planner's goal potential (`planner_env.goal_potential`), so
the shaping is plain progress toward the goal, undiscounted as for the
planner (see `planner_env.py` for why). The
action is a pusher offset of up to `ACTION_SCALE` px in the world frame,
like the workers' (flat-v4; flat-v3's was in the T's frame). Resets use the
worker's start aids: the pusher starts near the T on `near_start_prob` of
episodes and the T near a wall on `wall_start_prob`.

The observation follows the planners' (`planner_env.planner_features`):
world frame throughout, plus what moving the pusher every step needs (its
velocity and position) and, in place of a planner's last decision, the
previous action.

Attributes:
    FLAT_VERSION: Version of the observation and action layout, saved with
        every run so incompatible checkpoints are refused; bump it on any
        change.
    OBS_DIM: Length of the feature vector built by `flat_features`.
    ACTION_SCALE: Largest pusher offset per step, in pixels (the workers'
        largest push).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, override

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cs5446_project.env import Pose, make_env
from cs5446_project.planner_env import (
    GOAL_REWARD,
    SHAPING,
    TIME_PENALTY,
    TIMEOUT_REWARD,
    goal_potential,
)
from cs5446_project.worker_env import (
    MAX_ACTION_SCALE,
    decode_offset,
    place_block_near_wall,
    place_pusher_near_block,
    pusher_gap,
)

FLAT_VERSION = "flat-v4"
OBS_DIM = 21
ACTION_SCALE = MAX_ACTION_SCALE

_ARENA_CENTRE = 256.0
_ERR_SCALE = 100.0  # pixels
_VEL_SCALE = 200.0  # pixels/s


@dataclass(frozen=True)
class FlatRewardConfig:
    """Weights of the flat agent's reward (see the module docstring).

    Attributes:
        goal: Reward for reaching the goal.
        timeout: Reward per unit of best coverage when time runs out.
        time: Penalty per env step.
        shaping: Weight of the goal-distance shaping term.
        approach: Weight of the pusher-to-T approach term (as the worker's).
        gap_scale: Gap (pixels) at which the approach potential saturates.
    """

    goal: float = GOAL_REWARD
    timeout: float = TIMEOUT_REWARD
    time: float = TIME_PENALTY
    shaping: float = SHAPING
    approach: float = 0.5
    gap_scale: float = 300.0


def flat_features(info: dict, max_episode_steps: int, last_action=None) -> np.ndarray:
    """Builds the flat agent's observation from the env's `info` dict.

    Args:
        info: Info dict from `make_env` (needs `block_pose`, `goal_pose`,
            `pos_agent`, `vel_agent`, `coverage`, `max_coverage`,
            `elapsed_steps`).
        max_episode_steps: The env's time limit, for the time left.
        last_action: The previous policy output, or None at the episode start.

    Returns:
        float32 array of length `OBS_DIM`, all in the world frame. The first
        15 values are the planners' (`planner_features`): goal error, T pose,
        goal position, pusher offset from the T, current and best coverage,
        time left. Then the pusher's velocity and position, and the previous
        action (clipped to `[-1, 1]`).
    """
    block = Pose.from_array(info["block_pose"])
    goal = Pose.from_array(info["goal_pose"])
    err = block.error_to(goal)
    pusher = np.asarray(info["pos_agent"], dtype=np.float64)
    vel = np.asarray(info["vel_agent"], dtype=np.float64)
    time_left = 1.0 - info["elapsed_steps"] / max_episode_steps
    last = np.zeros(2) if last_action is None else np.clip(last_action, -1.0, 1.0)
    return np.concatenate(
        [
            err[:2] / _ERR_SCALE,
            [np.sin(err[2]), np.cos(err[2])],
            (np.array([block.x, block.y]) - _ARENA_CENTRE) / _ARENA_CENTRE,
            [np.cos(block.theta), np.sin(block.theta)],
            (np.array([goal.x, goal.y]) - _ARENA_CENTRE) / _ARENA_CENTRE,
            (pusher - (block.x, block.y)) / _ERR_SCALE,
            [info["coverage"], info["max_coverage"], time_left],
            vel / _VEL_SCALE,
            (pusher - _ARENA_CENTRE) / _ARENA_CENTRE,
            last,
        ]
    ).astype(np.float32)


def decode_flat_action(action, info: dict) -> np.ndarray:
    """Maps a flat policy output in `[-1, 1]^2` (world frame) to an env action."""
    return decode_offset(action, info, ACTION_SCALE, "world")


class FlatEnv(gym.Env):
    """One gym episode = one full Push-T episode, one policy action per env step.

    Args:
        max_episode_steps: Push-T time limit, in env steps.
        random_goal: Draw a random goal each episode (see `make_env`).
        near_start_prob: Probability that a reset places the pusher 5-40 px
            from the T.
        wall_start_prob: Probability that a reset places the T within 30 px
            of a wall.
        contain_block: Passed to `make_env`.
        reward: Reward weights.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_episode_steps: int = 600,
        random_goal: bool = True,
        near_start_prob: float = 0.75,
        wall_start_prob: float = 0.25,
        contain_block: bool = True,
        reward: FlatRewardConfig | dict | None = None,
    ):
        self.max_episode_steps = max_episode_steps
        self.random_goal = random_goal
        self.near_start_prob = near_start_prob
        self.wall_start_prob = wall_start_prob
        if isinstance(reward, dict):
            reward = FlatRewardConfig(**reward)
        self.reward_cfg = reward or FlatRewardConfig()
        self.env = make_env(
            obs_type="state",
            render_mode=None,
            # One extra step for the hold-still step after placing the pusher.
            max_episode_steps=max_episode_steps + 1,
            contain_block=contain_block,
            random_goal=random_goal,
        )
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._info: dict | None = None
        self._steps = 0
        self._last = None

    @override
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        _, self._info = self.env.reset(seed=seed, options=options)
        u = self.env.unwrapped
        if self.np_random.random() < self.wall_start_prob:
            place_block_near_wall(u, self.np_random)
        if self.np_random.random() < self.near_start_prob or pusher_gap(u) <= 0.0:
            place_pusher_near_block(u, self.np_random)
        # One step holding still, so `info` reflects the new positions; it
        # doesn't count against the episode's time.
        _, _, _, _, info = self.env.step(np.array(u.agent.position))
        self._info = {**info, "elapsed_steps": 0}
        self._steps = 0
        self._last = None
        return self._features(), {}

    @override
    def step(self, action):
        cfg = self.reward_cfg
        phi = goal_potential(self._info)
        gap = min(pusher_gap(self.env.unwrapped), cfg.gap_scale)
        target = decode_flat_action(action, self._info)
        _, _, terminated, truncated, info = self.env.step(target)
        self._steps += 1
        self._info = {**info, "elapsed_steps": self._steps}
        self._last = np.asarray(action, dtype=np.float64)

        success = bool(info["is_success"])
        done = terminated or truncated or self._steps >= self.max_episode_steps
        new_gap = min(pusher_gap(self.env.unwrapped), cfg.gap_scale)
        reward = (
            -cfg.time
            + cfg.shaping * (goal_potential(self._info) - phi)
            + cfg.approach * (gap - new_gap) / cfg.gap_scale
        )
        if success:
            reward += cfg.goal
        elif done:
            reward += cfg.timeout * info["max_coverage"]
        out = {
            "is_success": success,
            "max_coverage": info["max_coverage"],
            "elapsed_steps": self._steps,
        }
        # The time left is part of the observation, so running out of time is
        # a true end of the episode.
        return self._features(), float(reward), done, False, out

    @override
    def close(self):
        self.env.close()

    def _features(self) -> np.ndarray:
        return flat_features(self._info, self.max_episode_steps, self._last)

    def config(self) -> dict[str, Any]:
        """Returns the task settings, for saving next to a checkpoint."""
        return {
            "max_episode_steps": self.max_episode_steps,
            "random_goal": self.random_goal,
            "near_start_prob": self.near_start_prob,
            "wall_start_prob": self.wall_start_prob,
            "reward": asdict(self.reward_cfg),
            "action_scale": ACTION_SCALE,
            "flat_version": FLAT_VERSION,
            "obs_dim": OBS_DIM,
        }
