"""Pins the benchmark splits and conditions (bench-v1). A failure here means the
benchmark changed: agree it with the team and bump `benchmark.VERSION`."""

import functools
import json
from pathlib import Path

import pytest

from cs5446_project import benchmark, cli, registry
from cs5446_project.benchmark import PHYSICS, SPLITS, Split, run_benchmark

TINY = Split("tiny", 200_000, 2)


def test_frozen_splits():
    assert benchmark.VERSION == "bench-v1"
    assert SPLITS["train"].seeds == range(0, 100_000)
    assert SPLITS["dev"].seeds == range(200_000, 200_100)
    assert SPLITS["test"].seeds == range(100_000, 100_500)
    assert SPLITS["test100"].seeds == range(100_000, 100_100)


def test_splits_do_not_overlap():
    train, dev, test = (set(SPLITS[k].seeds) for k in ("train", "dev", "test"))
    assert not (train & dev or train & test or dev & test)
    assert set(SPLITS["test100"].seeds) <= test


def test_frozen_conditions():
    for s in PHYSICS.values():
        assert (s.max_episode_steps, s.control_hz) == (300, 10)
    assert PHYSICS["contained"].contain_block and not PHYSICS["original"].contain_block


def test_train_split_cannot_be_scored():
    with pytest.raises(ValueError):
        run_benchmark(lambda env: None, name="x", split="train", out_dir=None)


def test_run_writes_result_file(tmp_path):
    make = functools.partial(
        registry.build_agent, agent="hierarchical", planner="greedy", worker="scripted"
    )
    record = run_benchmark(make, name="h", split=TINY, metadata={"k": "v"}, out_dir=tmp_path)
    saved = json.loads((tmp_path / "h__tiny__contained.json").read_text())
    assert saved["episodes"] == 2 and [e["seed"] for e in saved["per_episode"]] == [
        200_000,
        200_001,
    ]
    assert saved["commands_version"] == "commands-v1" and saved["metadata"] == {"k": "v"}
    s = record["summary"]
    assert s["mean_decisions"] > 0 and s["mean_planner_latency_ms"] is not None
    assert "h" in benchmark.results_table(benchmark.load_results(tmp_path))


def test_parallel_matches_serial():
    make = functools.partial(registry.build_agent, agent="scripted")
    serial = run_benchmark(make, name="s", split=TINY, out_dir=None)
    parallel = run_benchmark(make, name="s", split=TINY, processes=2, out_dir=None)
    key = lambda r: [(e["seed"], e["success"], e["steps"]) for e in r["per_episode"]]
    assert key(serial) == key(parallel)


def test_cli_rejects_benchmark_with_rendering():
    with pytest.raises(SystemExit):
        cli.parse_args(["--benchmark", "dev", "--render"])


def test_cli_benchmarks_the_named_checkpoint(monkeypatch):
    seen = {}

    def run(make_agent, **kwargs):
        seen.update(make_agent=make_agent, **kwargs)
        return {"summary": {}, "path": "x"}

    monkeypatch.setattr(benchmark, "run_benchmark", run)
    cli.main(["--agent", "subgoal_hier", "--checkpoint", "runs/a", "--stochastic"]
             + ["--benchmark", "dev"])  # fmt: skip
    agent_kwargs = seen["make_agent"].keywords["agent_kwargs"]
    assert agent_kwargs["checkpoint"] == Path("runs/a") and agent_kwargs["deterministic"] is False
    assert seen["metadata"]["checkpoint"] == "runs/a" and seen["metadata"]["stochastic"] is True
