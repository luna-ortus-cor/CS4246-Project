"""Prints task rewards for a few steps: idle steps should be about -0.01."""

import numpy as np

from cs5446_project.benchmark import make_benchmark_env
from task_reward import TaskRewardWrapper

env = TaskRewardWrapper(make_benchmark_env())
obs, info = env.reset(seed=0)
for t in range(5):
    action = np.array(env.unwrapped.agent.position, dtype=np.float32)  # hold still
    obs, r, term, trunc, info = env.step(action)
    print(f"idle step {t}: reward={r:+.4f} env_reward={info['env_reward']:.3f}")
for t in range(5):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    print(f"random step {t}: reward={r:+.4f} coverage={info['coverage']:.3f}")