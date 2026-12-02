"""Runs eval_sac.py for every trained model, a few at a time."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

# (algo, features, reward, seeds, every, tag): every = checkpoint stride for --checkpoints,
# tag = run-name suffix for ablations ("" for the main runs).
RUNS = [
    ("sac", "norm", "task", [0, 1, 2, 3, 4], 5, ""),
    ("sac", "norm", "task", [0, 1, 2, 3, 4], 5, "5m"),
    ("sac", "norm", "env", [0, 1, 2], 5, ""),
    ("sac", "norm", "env", [0], 5, "g999"),
    ("ppo", "norm", "task", [0, 1, 2, 3, 4], 2, ""),
    ("ppo", "norm", "task", [0], 2, "ent01"),
]


def run(cmd):
    # One core per eval, so parallel jobs don't fight over threads.
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        return f"FAILED: {' '.join(cmd[2:])}\n{p.stderr[-2000:]}"
    return "\n".join(line for line in p.stdout.splitlines() if "success=" in line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--checkpoints", action="store_true", help="score checkpoints, not final models")
    parser.add_argument("--jobs", type=int, default=6, help="evals to run at once")
    args = parser.parse_args()
    if args.split == "test" and args.checkpoints:
        parser.error("pick checkpoints on dev; test is scored once")

    cmds = []
    for algo, features, reward, seeds, every, tag in RUNS:
        for seed in seeds:
            cmd = [
                sys.executable, "scripts/eval_sac.py",
                "--algo", algo, "--features", features, "--reward", reward,
                "--seed", str(seed), "--split", args.split,
            ]
            if tag:
                cmd += ["--tag", tag]
            if args.checkpoints:
                cmd += ["--checkpoints", "--every", str(every)]
            cmds.append(cmd)

    with ThreadPoolExecutor(args.jobs) as pool:
        for future in as_completed([pool.submit(run, c) for c in cmds]):
            print(future.result(), flush=True)