"""Observation transforms shared by train_sac.py and eval_sac.py.

Training wraps the env with `wrap_env`; evaluation calls `transform` inside the
agent's `act()`, because the benchmark builds its own env. Both use the same
function, so the policy sees identical inputs in training and eval.

Feature modes:
    raw: the env's "state" obs, unchanged: [agent_x, agent_y, block_x, block_y, block_theta].
    norm: the same 5 values scaled to [-1, 1].
"""

import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import TransformObservation

FEATURES = ("raw", "norm")


def normalize(obs):
    """Scales positions from [0, 512] and the angle from [0, 2pi) to [-1, 1]."""
    obs = np.asarray(obs, dtype=np.float32)
    out = np.empty(5, dtype=np.float32)
    out[:4] = obs[:4] / 256 - 1
    out[4] = obs[4] / np.pi - 1
    return out


def transform(obs, features):
    """Applies the transform for `features` to one observation."""
    return normalize(obs) if features == "norm" else obs


def wrap_env(env, features):
    """Wraps a training env so it returns observations for `features`."""
    if features == "raw":
        return env
    return TransformObservation(env, normalize, spaces.Box(-1, 1, (5,), np.float32))


def run_name(algo, features, seed, reward="env"):
    """Base name for models, checkpoints and logs; existing runs keep their names."""
    parts = [algo]
    if features != "raw":
        parts.append(features)
    if reward != "env":
        parts.append(reward)
    return "_".join(parts + [f"seed{seed}"])