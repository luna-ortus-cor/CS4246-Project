import json

import numpy as np
import pytest

from cs5446_project.commands import MacroCommand
from cs5446_project.env import Pose
from cs5446_project.planner_env import goal_potential, task_return
from cs5446_project.subgoal_env import (
    PLANNER_OBS_DIM,
    REACH_POS,
    WORKER_OBS_DIM,
    SubgoalPlannerEnv,
    SubgoalWorkerEnv,
    decode_planner_action,
    target_reached,
    worker_features,
)
from cs5446_project.train_subgoal import parse_args, train
from cs5446_project.worker_env import worker_features as macro_worker_features


def _info(block, pusher=(100.0, 100.0)):
    return {"block_pose": np.array(block), "pos_agent": np.array(pusher)}


@pytest.mark.parametrize("frame", ["t", "world"])
def test_workers_share_their_error_features(frame):
    info = {**_info([200.0, 200.0, 0.4]), "vel_agent": np.array([3.0, -1.0])}
    target = Pose(230.0, 190.0, 0.5)
    sub = worker_features(info, target, frame)
    macro = macro_worker_features(info, target, MacroCommand.RIGHT_CW, frame)
    # Same pusher and error inputs; the macro worker adds the command, then both end alike.
    np.testing.assert_array_equal(sub[:10], macro[:10])
    np.testing.assert_array_equal(sub[10:], macro[13:])


def test_targets():
    info = _info([200.0, 200.0, 0.0])
    sub = decode_planner_action([1.0, -0.5, 0.0], info)
    assert (sub.x, sub.y, sub.theta) == pytest.approx((240.0, 180.0, 0.0))
    assert target_reached(info, Pose(200.0 + REACH_POS - 0.1, 200.0, 0.0))
    assert not target_reached(info, Pose(200.0 + REACH_POS + 0.1, 200.0, 0.0))


def test_worker_env_episodes():
    env = SubgoalWorkerEnv(horizon=10)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (WORKER_OBS_DIM,)
    for _ in range(3):
        done, steps = False, 0
        while not done:
            obs, reward, term, trunc, info = env.step(env.action_space.sample())
            steps += 1
            done = term or trunc
            assert np.isfinite(reward)
        assert steps <= 10 and (term == info["is_success"])
        env.reset()
    env.close()


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("subgoal")
    args = parse_args(
        [
            "--worker-steps=2048",
            "--planner-env-steps=300",
            "--worker-envs=2",
            "--planner-envs=2",
            "--planner-n-steps=8",
            "--eval-episodes=1",
            "--max-episode-steps=40",
            f"--checkpoint-dir={out}",
            "--run-name=tiny",
        ]
    )
    return train(args)


def test_train_and_evaluate(tiny_run):
    for name in ("phases.csv", "eval.csv", "episodes.csv", "worker/final_model.zip"):
        assert (tiny_run / name).is_file()
    planner_steps = int((tiny_run / "planner" / "env_steps.txt").read_text())
    assert 300 <= planner_steps < 300 + 2 * 30


def test_planner_reward_is_task_return(tiny_run):
    env = SubgoalPlannerEnv(tiny_run / "worker" / "final_model.zip", max_episode_steps=40)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (PLANNER_OBS_DIM,)
    phi0, total, done = goal_potential(env._info), 0.0, False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        total += reward
    expected = task_return(
        info["is_success"],
        info["max_coverage"],
        info["elapsed_steps"],
        goal_potential(env._info) - phi0,
    )
    assert total == pytest.approx(expected, abs=1e-6)
    env.close()


def test_agent_runs(tiny_run):
    from cs5446_project import registry
    from cs5446_project.env import make_env
    from cs5446_project.rollout import run_episode

    env = make_env(max_episode_steps=15)
    agent = registry.build_agent(
        env,
        agent="subgoal_hier",
        agent_kwargs={"checkpoint": tiny_run},
    )
    assert agent.max_episode_steps == 40 and agent.worker_frame == "t"
    assert run_episode(env, agent, seed=0).steps == 15
    env.close()


def test_world_frame_worker_is_run_in_its_frame(tmp_path):
    out = train(
        parse_args(
            [
                "--worker-frame=world",
                "--worker-steps=2048",
                "--planner-env-steps=100",
                "--worker-envs=2",
                "--planner-envs=2",
                "--planner-n-steps=8",
                "--eval-episodes=1",
                "--max-episode-steps=20",
                f"--checkpoint-dir={tmp_path}",
                "--run-name=world",
            ]
        )
    )
    for phase in ("worker", "planner"):
        task = json.loads((out / phase / "config.json").read_text())["task"]
        assert task["worker_version"] == "worker-v3"
    env = SubgoalPlannerEnv(out / "worker" / "final_model.zip", max_episode_steps=20)
    assert env.worker_frame == "world"
    env.close()
