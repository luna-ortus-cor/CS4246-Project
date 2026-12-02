import argparse

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback

from cs5446_project.benchmark import make_benchmark_env
from obs_utils import FEATURES, run_name, wrap_env
from task_reward import TaskRewardWrapper
from gymnasium.wrappers import RescaleAction

ALGOS = {"sac": SAC, "ppo": PPO}
REWARDS = ("env", "task")

torch.set_num_threads(1)

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--seed", type=int, required=True, help="random seed for initialization")
  parser.add_argument("--timesteps", type=int, required=True, help="total number of timesteps to run")
  parser.add_argument("--save_freq", type=int, default=100000)
  parser.add_argument("--resume", default=None, help="model .zip to continue training from")
  parser.add_argument("--features", choices=FEATURES, default="raw", help="observation transform")
  parser.add_argument("--algo", choices=ALGOS, default="sac")
  parser.add_argument("--reward", choices=REWARDS, default="env", help="env: gym-pusht's; task: Marcus's")
  parser.add_argument("--gamma", type=float, default=None, help="default: 0.999 for task, 0.99 for env")
  parser.add_argument("--ent_coef", type=float, default=None, help="PPO entropy bonus (SB3 default 0)")
  parser.add_argument("--tag", default="", help="suffix for the run name, for ablations")
  args = parser.parse_args()

  env = make_benchmark_env()
  if args.reward == "task":
    env = TaskRewardWrapper(env)

  if args.algo == "ppo":
    # PPO clips rather than squashes, so it needs actions in [-1, 1]; SAC rescales itself.
    env = RescaleAction(env, -1.0, 1.0)
  env = wrap_env(env, args.features)

  Algo = ALGOS[args.algo]
  name = run_name(args.algo, args.features, args.seed, args.reward)
  if args.tag:
    name += f"_{args.tag}"
  # The task reward's shaping is undiscounted; Marcus pairs it with gamma 0.999.
  gamma = args.gamma if args.gamma is not None else (0.999 if args.reward == "task" else 0.99)
  extra = {} if args.ent_coef is None else {"ent_coef": args.ent_coef}

  checkpoint_callback = CheckpointCallback(
    save_freq=args.save_freq,
    save_path=f"models/{name}_checkpoint",
    name_prefix=args.algo
  )
  if args.resume:
    model = Algo.load(args.resume, env=env, tensorboard_log="runs")
  else:
    model = Algo("MlpPolicy", env, verbose=1, seed=args.seed, gamma=gamma, tensorboard_log="runs", **extra)

  model.learn(reset_num_timesteps=not args.resume, callback=checkpoint_callback, total_timesteps=args.timesteps, tb_log_name=name)
  model.save(f"models/{name}")