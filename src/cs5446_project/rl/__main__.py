"""CLI: `python -m cs5446_project.rl {bc,train,eval} ...`.

Typical pipeline:

    bc     -> data/rl/child_bc.pt      clone the scripted worker into the child
    train  --parent random --no-train-parent --init child_bc.pt
           -> child.pt                 TD3 refinement of the child alone
    train  --init child.pt --freeze-child                  parent over a frozen child
    train  --init child.pt --relabel {none,hiro,hac}       joint training
    eval   --ckpt <dir>/best.pt        deterministic evaluation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs5446_project.rl import child as ch
from cs5446_project.rl import features as F
from cs5446_project.rl.hrl import HRLConfig, HRLTrainer, heuristic_parent
from cs5446_project.rl.td3 import TD3, TD3Config, load_policy, save_policy


def _bc(args: argparse.Namespace) -> None:
    out = Path(args.out)
    cache = out.with_suffix(".npz")
    if cache.exists():
        data = dict(np.load(cache))
    else:
        data = ch.collect_bc_data(args.steps, seed=args.seed)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **data)
    child = TD3(F.CHILD_DIM, 2, TD3Config(hidden=args.hidden, layers=args.layers), args.device)
    ch.train_bc(child.actor, data, epochs=args.epochs, seed=args.seed, power=args.act_power)
    child.actor_t.load_state_dict(child.actor.state_dict())
    save_policy(out, child=child.state_dict(), config={"act_power": args.act_power})
    print("scripted:", json.dumps(ch.evaluate_child(ch.scripted_policy(), 100)))
    print(
        "bc child:",
        json.dumps(ch.evaluate_child(ch.actor_policy(child.actor, args.act_power), 100)),
    )


def _tiers(args: argparse.Namespace) -> tuple[tuple[float, float], ...]:
    """Reach-bonus tiers from `--reach-tiers "px:deg,..."` (or the `--reach-fine` shortcut)."""
    if args.reach_tiers:
        tiers = tuple(
            (float(a), float(b)) for a, b in (t.split(":") for t in args.reach_tiers.split(","))
        )
        if not tiers or any(px <= 0 or deg <= 0 for px, deg in tiers):
            raise ValueError(f"bad --reach-tiers {args.reach_tiers!r}")
        return tiers
    return ((5.0, 3.0), (2.0, 1.5)) if args.reach_fine else ((5.0, 3.0),)


def _train(args: argparse.Namespace) -> None:
    cfg = HRLConfig(
        c=args.c,
        total_steps=args.steps,
        start_steps=args.start_steps,
        relabel=args.relabel,
        train_child=not args.freeze_child,
        train_parent=not args.no_train_parent,
        parent_policy=args.parent,
        child_utd=args.child_utd,
        parent_utd=args.parent_utd,
        child_noise=args.child_noise,
        p_her=args.p_her,
        test_prob=args.test_prob,
        test_frac=args.test_frac,
        bc_weight=args.bc_weight,
        critic_warmup=args.critic_warmup,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        act_power=args.act_power,
        reach_bonus=args.reach_bonus,
        reach_tiers=_tiers(args),
        dense_weight=args.dense_weight,
        hidden=args.hidden,
        layers=args.layers,
        device=args.device,
        noise_anneal=args.noise_anneal,
    )
    bc_data = dict(np.load(args.bc_data)) if args.bc_data else None
    trainer = HRLTrainer(cfg, args.out, init=args.init, bc_data=bc_data)
    try:
        trainer.train()
    finally:
        trainer.close()


def _eval(args: argparse.Namespace) -> None:
    power = load_policy(args.ckpt).get("config", {}).get("act_power", 1.0)
    cfg = HRLConfig(c=args.c, eval_episodes=args.episodes, act_power=power)
    trainer = HRLTrainer(cfg, Path(args.ckpt).parent / "eval_tmp", init=args.ckpt)
    parent_fn = heuristic_parent if args.parent == "heuristic" else None
    res = trainer.evaluate(args.episodes, seed=args.seed, parent_fn=parent_fn)
    trainer.close()
    print(json.dumps(res, indent=2))


def _eval_child(args: argparse.Namespace) -> None:
    blobs = load_policy(args.ckpt)
    power = blobs.get("config", {}).get("act_power", 1.0)
    child = TD3.from_state_dict(blobs["child"])
    policy = ch.actor_policy(child.actor, power)
    print("random subgoals:", json.dumps(ch.evaluate_child(policy, args.windows, args.c)))
    print("fine positioning:", json.dumps(ch.evaluate_precision(policy, args.windows, args.c)))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m cs5446_project.rl")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bc", help="behaviour-clone the scripted worker into the child")
    b.add_argument("--out", default="data/rl/child_bc.pt")
    b.add_argument("--steps", type=int, default=120_000)
    b.add_argument("--epochs", type=int, default=15)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--act-power", type=float, default=1.0, help="child action curve exponent")
    b.add_argument("--hidden", type=int, default=256)
    b.add_argument("--layers", type=int, default=2)
    b.add_argument("--device", default="auto", help="cpu, cuda or auto")

    t = sub.add_parser("train", help="TD3 training of child and/or parent")
    t.add_argument("--out", required=True)
    t.add_argument("--init", default=None, help="checkpoint with child/parent blobs")
    t.add_argument("--steps", type=int, default=200_000)
    t.add_argument("--start-steps", type=int, default=5_000)
    t.add_argument("--c", type=int, default=20)
    t.add_argument("--relabel", choices=["none", "hiro", "hac"], default="none")
    t.add_argument("--freeze-child", action="store_true")
    t.add_argument("--no-train-parent", action="store_true")
    t.add_argument("--parent", choices=["learned", "random"], default="learned")
    t.add_argument("--child-utd", type=float, default=0.5)
    t.add_argument("--parent-utd", type=float, default=2.0)
    t.add_argument("--child-noise", type=float, default=0.15)
    t.add_argument("--p-her", type=float, default=None)
    t.add_argument("--test-prob", type=float, default=0.3)
    t.add_argument("--test-frac", type=float, default=0.5)
    t.add_argument("--bc-weight", type=float, default=0.0)
    t.add_argument("--bc-data", default=None, help="npz from the bc step, for --bc-weight")
    t.add_argument("--critic-warmup", type=int, default=2_000)
    t.add_argument("--eval-every", type=int, default=20_000)
    t.add_argument("--eval-episodes", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--act-power", type=float, default=1.0, help="must match the child checkpoint")
    t.add_argument("--reach-bonus", type=float, default=0.0)
    t.add_argument(
        "--reach-fine",
        action="store_true",
        help="add a 2 px / 1.5 deg bonus tier (about what success needs)",
    )
    t.add_argument(
        "--reach-tiers",
        default=None,
        help='bonus tolerances "px:deg,px:deg,...", e.g. "5:3,2:1.5,1:0.75" (overrides --reach-fine)',
    )
    t.add_argument(
        "--dense-weight", type=float, default=0.0, help="weight of a progress reward term"
    )
    t.add_argument("--hidden", type=int, default=256, help="width of new networks")
    t.add_argument("--layers", type=int, default=2, help="hidden layers of new networks")
    t.add_argument("--device", default="auto", help="cpu, cuda or auto")
    t.add_argument("--noise-anneal", action="store_true")

    e = sub.add_parser("eval", help="evaluate a checkpoint")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--parent", choices=["learned", "heuristic"], default="learned")
    e.add_argument("--episodes", type=int, default=50)
    e.add_argument("--seed", type=int, default=50_000)
    e.add_argument("--c", type=int, default=20)

    ec = sub.add_parser("eval-child", help="subgoal-reaching quality of the child alone")
    ec.add_argument("--ckpt", required=True)
    ec.add_argument("--windows", type=int, default=200)
    ec.add_argument("--c", type=int, default=20)

    args = p.parse_args(argv)
    {"bc": _bc, "train": _train, "eval": _eval, "eval-child": _eval_child}[args.cmd](args)
    torch.set_num_threads(torch.get_num_threads())


if __name__ == "__main__":
    main()
