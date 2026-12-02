"""Task reward for training, copied from FEAT/Marcus_hierarchical_agent.

Constants and formulas from planner_env.py (task reward, goal_potential),
flat_env.py (approach weight, FlatEnv.step) and worker_env.py (pusher_gap):

    r = -0.01                                    # time spent
        + 1.0 * (phi(s') - phi(s))               # T moved toward the goal
        + 0.5 * (gap - gap') / 300               # pusher moved toward the T
        + 10 * [success]                         # goal reached (episode ends)
        + 5 * best_coverage * [time ran out]

phi = -(position error / 30 px + angle error / 20 deg), undiscounted.
Training only: the benchmark scores success and coverage, not reward.
"""

import gymnasium as gym
import numpy as np

from cs5446_project.env import Pose

GOAL_REWARD = 10.0
TIMEOUT_REWARD = 5.0
TIME_PENALTY = 0.01
SHAPING = 1.0
APPROACH = 0.5
GAP_SCALE = 300.0
POTENTIAL_POS = 30.0
POTENTIAL_ANG = float(np.deg2rad(20.0))
PUSHER_RADIUS = 15.0


def goal_potential(info):
    """Minus the T's distance to the goal: -(pos error / 30 px + angle error / 20 deg)."""
    err = Pose.from_array(info["block_pose"]).error_to(Pose.from_array(info["goal_pose"]))
    return -float(np.hypot(err[0], err[1]) / POTENTIAL_POS + abs(err[2]) / POTENTIAL_ANG)


def pusher_gap(unwrapped_env):
    """Distance (pixels) between the pusher's edge and the T's surface; 0 when touching."""
    p = unwrapped_env.agent.position
    dist = min(shape.point_query(p).distance for shape in unwrapped_env.block.shapes)
    return max(0.0, float(dist) - PUSHER_RADIUS)


class TaskRewardWrapper(gym.Wrapper):
    """Replaces gym-pusht's coverage reward with the task reward above.

    The original reward is kept in `info["env_reward"]`.
    """

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._phi = goal_potential(info)
        self._gap = min(pusher_gap(self.env.unwrapped), GAP_SCALE)
        self._best = info["coverage"]
        return obs, info

    def step(self, action):
        obs, env_reward, terminated, truncated, info = self.env.step(action)
        phi = goal_potential(info)
        gap = min(pusher_gap(self.env.unwrapped), GAP_SCALE)
        self._best = max(self._best, info["coverage"])
        reward = (
            -TIME_PENALTY
            + SHAPING * (phi - self._phi)
            + APPROACH * (self._gap - gap) / GAP_SCALE
        )
        if info["is_success"]:
            reward += GOAL_REWARD
        elif truncated:
            reward += TIMEOUT_REWARD * self._best
        self._phi, self._gap = phi, gap
        info["env_reward"] = float(env_reward)
        return obs, float(reward), terminated, truncated, info