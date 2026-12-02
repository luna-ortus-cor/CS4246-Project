import argparse
from functools import partial
from pathlib import Path

from stable_baselines3 import PPO, SAC

from cs5446_project.agents.base import Agent
from cs5446_project.benchmark import run_benchmark
from obs_utils import FEATURES, run_name, transform
import numpy as np

ALGOS = {"sac": SAC, "ppo": PPO}
REWARDS = ("env", "task")


class SBAgent(Agent):
    def __init__(self, observation_space, action_space, model_path, features, algo):
        super().__init__(observation_space, action_space)
        self.model = ALGOS[algo].load(model_path)
        self.features = features
        self.algo = algo

    def act(self, obs, info):
        action, _ = self.model.predict(transform(obs, self.features), deterministic=True)
        if self.algo == "ppo":
            # Undo RescaleAction from training: [-1, 1] -> [0, 512].
            action = np.clip((action + 1) * 256, 0, 512)
        return action


def make_agent(env, model_path, features, algo):
    return SBAgent(env.observation_space, env.action_space, model_path, features, algo)


def evaluate(model_path, name, args):
    factory = partial(make_agent, model_path=model_path, features=args.features, algo=args.algo)
    s = run_benchmark(factory, name=name, split=args.split, physics=args.physics)["summary"]
    print(
        f"{name}: success={s['success_rate']:.2f} "
        f"coverage={s['mean_final_coverage']:.3f} steps={s['mean_steps']:.0f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--physics", default="contained")
    parser.add_argument("--algo", choices=ALGOS, default="sac")
    parser.add_argument("--features", choices=FEATURES, default="raw", help="must match training")
    parser.add_argument("--reward", choices=REWARDS, default="env", help="training reward, to find the files")
    parser.add_argument("--model", default=None, help="model path (default: from the options above)")
    parser.add_argument("--checkpoints", action="store_true", help="score this seed's checkpoints")
    parser.add_argument("--every", type=int, default=5, help="with --checkpoints: score every Nth")
    parser.add_argument("--tag", default="", help="suffix of an ablation run's name, e.g. g999")
    args = parser.parse_args()

    base = run_name(args.algo, args.features, args.seed, args.reward)
    label = f"{args.algo}-flat"
    if args.features != "raw":
        label += f"-{args.features}"
    if args.reward != "env":
        label += f"-{args.reward}"
    if args.tag:
        base += f"_{args.tag}"
        label += f"-{args.tag}"

    if args.checkpoints:
        ckpt_dir = Path(f"models/{base}_checkpoint")
        ckpts = {int(p.stem.split("_")[-2]): p for p in ckpt_dir.glob(f"{args.algo}_*_steps.zip")}
        if not ckpts:
            raise SystemExit(f"no checkpoints found in {ckpt_dir}")
        for steps in sorted(ckpts)[args.every - 1 :: args.every]:
            evaluate(ckpts[steps], f"{label}-seed{args.seed}-{steps}", args)
    elif args.model:
        p = Path(args.model)
        evaluate(p, f"{p.parent.name}-{p.stem}", args)
    else:
        evaluate(f"models/{base}", f"{label}-seed{args.seed}", args)