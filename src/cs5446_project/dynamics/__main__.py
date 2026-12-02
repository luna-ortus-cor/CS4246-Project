"""CLI: `python -m cs5446_project.dynamics {collect,train,eval} ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cs5446_project.dynamics import data as dd
from cs5446_project.dynamics import model as dm


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m cs5446_project.dynamics")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="collect transitions from the true simulator")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--steps", type=int, default=300_000)
    c.add_argument("--seed", type=int, default=0, help="seed of the first episode")

    t = sub.add_parser("train", help="train the ensemble")
    t.add_argument("--train", type=Path, required=True)
    t.add_argument("--val", type=Path, required=True)
    t.add_argument("--out", type=Path, default=Path("data/dynamics/ensemble.pt"))
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--members", type=int, default=5)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--loss", choices=["mse+var", "nll"], default="mse+var")
    t.add_argument("--geometry", action="store_true", help="add T-geometry input features")
    t.add_argument("--device", default="auto", help="cpu, cuda or auto")
    t.add_argument(
        "--model", choices=["ensemble", "jump-sde"], default="ensemble", help="dynamics model"
    )
    t.add_argument("--substeps", type=int, default=4, help="jump-sde Euler steps per control step")

    e = sub.add_parser("eval", help="multi-step error split by contact")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--test", type=Path, required=True)
    e.add_argument("--mode", choices=["mean", "ts"], default="mean")
    e.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    if args.cmd == "collect":
        data = dd.collect(args.steps, seed=args.seed)
        dd.save(args.out, data)
        print(f"saved {len(data['state'])} transitions to {args.out}")
    elif args.cmd == "train":
        from cs5446_project.dynamics.train import train

        if args.model == "jump-sde":
            from cs5446_project.dynamics import sde

            sde.train(
                dd.load(args.train),
                dd.load(args.val),
                args.out,
                hidden=args.hidden,
                layers=args.layers,
                substeps=args.substeps,
                epochs=args.epochs,
                seed=args.seed,
                geometry=args.geometry,
                device=args.device,
            )
            return
        train(
            dd.load(args.train),
            dd.load(args.val),
            args.out,
            members=args.members,
            hidden=args.hidden,
            layers=args.layers,
            epochs=args.epochs,
            seed=args.seed,
            loss_type=args.loss,
            geometry=args.geometry,
            device=args.device,
        )
    else:
        from cs5446_project.dynamics import evaluate as ev
        from cs5446_project.env import make_env
        from cs5446_project.sim import Simulator

        model, data = dm.load(args.model), dd.load(args.test)
        env = make_env(render_mode=None)
        sim = Simulator(env)
        result = ev.evaluate(model, data, mode=args.mode, sim=sim)
        print(ev.format_table(result))
        dis = ev.one_step_disagreement(model, data)
        print("\none-step ensemble disagreement (px):", json.dumps(dis))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps({"multistep": result, "disagreement": dis}, indent=2))


if __name__ == "__main__":
    main()
