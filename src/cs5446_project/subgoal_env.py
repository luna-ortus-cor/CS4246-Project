"""Continuous-subgoal hierarchy: training tasks for its worker and planner.

The macro-command hierarchy (`worker_env.py`, `planner_env.py`) gives the
planner the 26 discrete commands of the frozen interface. This variant
removes the discrete commands, so the comparison with the flat agent tests
hierarchy itself rather than one command design. It follows the
configuration that did best over five seeds in the experiment log (E8):

- The planner's action is a continuous target pose for the T, up to
  `MAX_SUBGOAL_POS` px and `MAX_SUBGOAL_ANG` rad from its current pose
  (world frame). Each decision runs the worker for up to `HORIZON` env steps,
  or until the target is reached.
- One goal-conditioned worker reaches any such target. It shares the
  macro-command worker's error features (`worker_env.target_error_features`)
  and action (`worker_env.decode_action`, with its own push size), so the
  two hierarchies' workers differ only in what the planner tells them.
  (E8's worker instead divided the error by 40 px / 30 deg and 3 px / 2 deg,
  and had its push size set by the remaining error.)

Rewards follow the other tasks. The worker is paid like `WorkerEnv`:
progress in subgoal cost (position error / `COST_POS` + angle error /
`COST_ANG`, capped), pusher approach, a time penalty and a bonus when the
target is reached. The planner is paid exactly `PlannerEnv`'s task reward,
so all three methods optimise the same task reward.

Variants tried and dropped (experiment log): looser intermediate targets
(E11) widened the spread across seeds without raising the mean, and
separate coarse and fine workers (E19, E19b) were worse, or at best equal
when the fine one started from the coarse one's weights.

Attributes:
    MAX_SUBGOAL_POS, MAX_SUBGOAL_ANG: Largest target offset per decision.
    HORIZON: Env-step budget per decision.
    REACH_POS, REACH_ANG: Tolerance for a target to count as reached.
    WORKER_OBS_DIM, PLANNER_OBS_DIM: Feature lengths.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, override

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cs5446_project.env import Pose, make_env, wall_clearance
from cs5446_project.planner_env import PlannerRewardConfig, goal_potential, planner_features
from cs5446_project.worker_env import (
    ACTION_DIM,
    DEFAULT_FRAME,
    MIN_SUBGOAL_CLEARANCE,
    WORKER_VERSIONS,
    decode_action,
    place_block_near_wall,
    place_pusher_near_block,
    pusher_gap,
    target_error_features,
    to_frame,
)

MAX_SUBGOAL_POS = 40.0
MAX_SUBGOAL_ANG = np.deg2rad(30.0)
HORIZON = 30
REACH_POS = 3.0
REACH_ANG = np.deg2rad(2.0)
COST_POS = 10.0
COST_ANG = np.deg2rad(6.0)
WORKER_OBS_DIM = 16
PLANNER_OBS_DIM = 16 + 3

_ARENA_CENTRE = 256.0
_POS_SCALE = 100.0
_VEL_SCALE = 200.0


def subgoal_error(info: dict, subgoal: Pose) -> np.ndarray:
    """`[dx, dy, dtheta]` from the T's current pose to `subgoal` (world frame)."""
    return Pose.from_array(info["block_pose"]).error_to(subgoal)


def target_reached(info: dict, subgoal: Pose) -> bool:
    """Whether the T is within `REACH_POS` and `REACH_ANG` of `subgoal`."""
    err = subgoal_error(info, subgoal)
    return bool(np.hypot(err[0], err[1]) <= REACH_POS and abs(err[2]) <= REACH_ANG)


def worker_features(info: dict, subgoal: Pose, frame: str = DEFAULT_FRAME) -> np.ndarray:
    """The goal-conditioned worker's observation.

    Like `worker_env.worker_features`, in the same `frame` and with the same
    target error features, but no command fields.

    Args:
        info: Info dict from `make_env`.
        subgoal: Target T pose.
        frame: "t" or "world" (`worker_env.to_frame`).

    Returns:
        float32 array of length `WORKER_OBS_DIM`.
    """
    bx, by, bth = (float(v) for v in info["block_pose"][:3])
    rotation = to_frame(info, frame)
    pusher = np.asarray(info["pos_agent"], dtype=np.float64)
    vel = np.asarray(info["vel_agent"], dtype=np.float64)
    return np.concatenate(
        [
            rotation @ (pusher - (bx, by)) / _POS_SCALE,
            rotation @ vel / _VEL_SCALE,
            target_error_features(subgoal_error(info, subgoal), rotation),
            (np.array([bx, by]) - _ARENA_CENTRE) / _ARENA_CENTRE,
            [np.cos(bth), np.sin(bth)],
            (pusher - _ARENA_CENTRE) / _ARENA_CENTRE,
        ]
    ).astype(np.float32)


def decode_planner_action(action, info: dict) -> Pose:
    """Maps the planner's `[-1, 1]^3` output to a target pose for the T."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    block = Pose.from_array(info["block_pose"])
    return Pose(
        block.x + a[0] * MAX_SUBGOAL_POS,
        block.y + a[1] * MAX_SUBGOAL_POS,
        block.theta + a[2] * MAX_SUBGOAL_ANG,
    )


def planner_obs(info: dict, last_action, last_reached: bool, max_episode_steps: int) -> np.ndarray:
    """The planner's observation: `planner_features` without the command
    one-hot, plus its last action."""
    base = planner_features(info, None, last_reached, max_episode_steps)[:16]
    last = np.zeros(3) if last_action is None else np.clip(last_action, -1.0, 1.0)
    return np.concatenate([base, last]).astype(np.float32)


@dataclass(frozen=True)
class SubgoalWorkerReward:
    """Weights of the worker's reward (as `worker_env.RewardConfig`)."""

    progress: float = 1.0
    approach: float = 0.5
    time: float = 0.01
    success_bonus: float = 2.0
    gap_scale: float = 300.0
    cost_cap: float = 8.0


class SubgoalWorkerEnv(gym.Env):
    """One gym episode = reaching one random target pose.

    Targets are drawn around the T's current pose, from tiny to full-size
    (the offset fraction is squared-uniform, so small targets are common:
    the final alignment needs them), keeping the T clear of the walls. As in
    `WorkerEnv`, the physics state carries over between targets and the
    env is hard-reset every `targets_per_reset` targets, with the pusher
    started near the T (`near_start_prob`) and the T near a wall
    (`wall_start_prob`) on some resets.

    Args:
        horizon: Env-step budget per target.
        targets_per_reset: Targets between hard resets.
        near_start_prob: Probability of placing the pusher near the T.
        wall_start_prob: Probability of placing the T near a wall.
        reward: Reward weights.
        contain_block: Passed to `make_env`.
        frame: The worker's observation and action frame, "t" or "world"
            (`worker_env.to_frame`).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        horizon: int = HORIZON,
        targets_per_reset: int = 8,
        near_start_prob: float = 0.75,
        wall_start_prob: float = 0.25,
        reward: SubgoalWorkerReward | dict | None = None,
        contain_block: bool = True,
        frame: str = DEFAULT_FRAME,
    ):
        if frame not in WORKER_VERSIONS:
            raise ValueError(f"unknown worker frame {frame!r}; use one of {list(WORKER_VERSIONS)}")
        self.frame = frame
        self.horizon = horizon
        self.targets_per_reset = targets_per_reset
        self.near_start_prob = near_start_prob
        self.wall_start_prob = wall_start_prob
        if isinstance(reward, dict):
            reward = SubgoalWorkerReward(**reward)
        self.reward_cfg = reward or SubgoalWorkerReward()
        self.env = make_env(
            obs_type="state", render_mode=None, contain_block=contain_block, random_goal=True
        )
        self.observation_space = spaces.Box(-np.inf, np.inf, (WORKER_OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)
        self.subgoal: Pose | None = None
        self._info: dict | None = None
        self._needs_hard_reset = True
        self._targets = 0
        self._steps = 0
        self._cost = 0.0
        self._gap = 0.0

    @override
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None or self._needs_hard_reset or self._targets >= self.targets_per_reset:
            _, self._info = self.env.reset(seed=seed)
            u = self.env.unwrapped
            if self.np_random.random() < self.wall_start_prob:
                place_block_near_wall(u, self.np_random)
            if self.np_random.random() < self.near_start_prob or pusher_gap(u) <= 0.0:
                place_pusher_near_block(u, self.np_random)
            u.agent.velocity = (0.0, 0.0)
            _, _, _, _, self._info = self.env.step(np.array(u.agent.position))
            self._needs_hard_reset = False
            self._targets = 0
        self.subgoal = self._sample_target()
        self._targets += 1
        self._steps = 0
        self._cost = self._capped_cost()
        self._gap = self._capped_gap()
        return self._features(), {}

    def _sample_target(self) -> Pose:
        u = self.env.unwrapped
        block = Pose.from_array(self._info["block_pose"])
        for _ in range(20):
            frac = self.np_random.random() ** 2
            ang = self.np_random.uniform(-np.pi, np.pi)
            rot = self.np_random.uniform(-1.0, 1.0) * self.np_random.random() ** 2
            target = Pose(
                block.x + frac * MAX_SUBGOAL_POS * np.cos(ang),
                block.y + frac * MAX_SUBGOAL_POS * np.sin(ang),
                block.theta + rot * MAX_SUBGOAL_ANG,
            )
            # Skip targets the T already satisfies (free successes) and ones
            # that would put it into a wall.
            if not target_reached(self._info, target) and (
                wall_clearance(u, target.to_array()) >= MIN_SUBGOAL_CLEARANCE
            ):
                break
        return target

    @override
    def step(self, action):
        target = decode_action(action, self._info, self.frame)
        _, _, inner_term, inner_trunc, self._info = self.env.step(target)
        self._steps += 1
        cost, gap = self._capped_cost(), self._capped_gap()
        reached = target_reached(self._info, self.subgoal)
        cfg = self.reward_cfg
        reward = (
            cfg.progress * (self._cost - cost)
            + cfg.approach * (self._gap - gap) / cfg.gap_scale
            - cfg.time
            + (cfg.success_bonus if reached else 0.0)
        )
        self._cost, self._gap = cost, gap
        if inner_term or inner_trunc:
            self._needs_hard_reset = True
        truncated = not reached and (self._steps >= self.horizon or self._needs_hard_reset)
        info = {"is_success": reached, "subgoal_cost": cost}
        return self._features(), float(reward), reached, truncated, info

    @override
    def close(self):
        self.env.close()

    def _features(self) -> np.ndarray:
        return worker_features(self._info, self.subgoal, self.frame)

    def _capped_cost(self) -> float:
        err = subgoal_error(self._info, self.subgoal)
        cost = np.hypot(err[0], err[1]) / COST_POS + abs(err[2]) / COST_ANG
        return float(min(cost, self.reward_cfg.cost_cap))

    def _capped_gap(self) -> float:
        return min(pusher_gap(self.env.unwrapped), self.reward_cfg.gap_scale)

    def config(self) -> dict[str, Any]:
        """Returns the task settings, for saving next to a checkpoint."""
        return {
            "horizon": self.horizon,
            "targets_per_reset": self.targets_per_reset,
            "near_start_prob": self.near_start_prob,
            "wall_start_prob": self.wall_start_prob,
            "reward": asdict(self.reward_cfg),
            "worker_version": WORKER_VERSIONS[self.frame],
            "obs_dim": WORKER_OBS_DIM,
        }


class SubgoalPlannerEnv(gym.Env):
    """One gym step = one target pose, reached by a frozen worker policy.

    The reward is `PlannerEnv`'s task reward (see `planner_env.py`).

    Args:
        worker_checkpoint: The worker's SB3 PPO model `.zip`.
        horizon: Env-step budget per decision.
        max_episode_steps: Push-T time limit, in env steps.
        random_goal: Draw a random goal each episode.
        contain_block: Passed to `make_env`.
        reward: Task reward weights.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        worker_checkpoint: str,
        horizon: int = HORIZON,
        max_episode_steps: int = 600,
        random_goal: bool = True,
        contain_block: bool = True,
        reward: PlannerRewardConfig | dict | None = None,
    ):
        from stable_baselines3 import PPO

        # Imported here: the agents package imports this module.
        from cs5446_project.agents.neural_worker import check_compatible, task_config

        self.worker_checkpoint = str(worker_checkpoint)
        self.worker_frame = check_compatible(
            self.worker_checkpoint,
            task_config(self.worker_checkpoint),
            WORKER_OBS_DIM,
            commands=False,
        )
        self.worker = PPO.load(self.worker_checkpoint, device="cpu")
        self.horizon = horizon
        self.max_episode_steps = max_episode_steps
        self.random_goal = random_goal
        if isinstance(reward, dict):
            reward = PlannerRewardConfig(**reward)
        self.reward_cfg = reward or PlannerRewardConfig()
        self.env = make_env(
            obs_type="state",
            render_mode=None,
            max_episode_steps=max_episode_steps,
            contain_block=contain_block,
            random_goal=random_goal,
        )
        self.observation_space = spaces.Box(-np.inf, np.inf, (PLANNER_OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self._info: dict | None = None
        self._last = None
        self._last_reached = False

    @override
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        _, self._info = self.env.reset(seed=seed, options=options)
        self._last, self._last_reached = None, False
        return self._features(), {}

    @override
    def step(self, action):
        subgoal = decode_planner_action(action, self._info)
        phi = goal_potential(self._info)
        steps, done = 0, False
        while not done and steps < self.horizon:
            features = worker_features(self._info, subgoal, self.worker_frame)
            a, _ = self.worker.predict(features, deterministic=True)
            target = decode_action(a, self._info, self.worker_frame)
            _, _, terminated, truncated, self._info = self.env.step(target)
            steps += 1
            done = terminated or truncated
            if target_reached(self._info, subgoal):
                break
        success = bool(self._info["is_success"])
        cfg = self.reward_cfg
        reward = -cfg.time * steps + cfg.shaping * (goal_potential(self._info) - phi)
        if success:
            reward += cfg.goal
        elif done:
            reward += cfg.timeout * self._info["max_coverage"]
        self._last = np.asarray(action, dtype=np.float64)
        self._last_reached = target_reached(self._info, subgoal)
        info = {
            "is_success": success,
            "command_steps": steps,
            "reached": self._last_reached,
            "max_coverage": self._info["max_coverage"],
            "elapsed_steps": self._info["elapsed_steps"],
        }
        return self._features(), float(reward), done, False, info

    @override
    def close(self):
        self.env.close()

    def _features(self) -> np.ndarray:
        return planner_obs(self._info, self._last, self._last_reached, self.max_episode_steps)

    def config(self) -> dict[str, Any]:
        """Returns the task settings, for saving next to a checkpoint."""
        return {
            "worker_checkpoint": self.worker_checkpoint,
            "horizon": self.horizon,
            "max_episode_steps": self.max_episode_steps,
            "random_goal": self.random_goal,
            "reward": asdict(self.reward_cfg),
            "worker_version": WORKER_VERSIONS[self.worker_frame],
            "obs_dim": PLANNER_OBS_DIM,
        }
