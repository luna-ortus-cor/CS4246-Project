import json

import numpy as np
import pytest

from cs5446_project import registry
from cs5446_project.agents.neural_flat import NeuralFlatAgent
from cs5446_project.env import make_env
from cs5446_project.flat_env import (
    ACTION_SCALE,
    OBS_DIM,
    FlatEnv,
    decode_flat_action,
    flat_features,
)
from cs5446_project.rollout import run_episode
from cs5446_project.train_flat import parse_args, train


def test_flat_env_episode():
    env = FlatEnv(max_episode_steps=25)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    steps, done = 0, False
    while not done:
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        steps += 1
        assert np.isfinite(reward) and not truncated
    assert steps == 25 or info["is_success"]
    assert info["elapsed_steps"] == steps
    env.close()


def test_flat_sees_the_planners_inputs_plus_its_own():
    from cs5446_project.planner_env import planner_features

    info = {
        "block_pose": np.array([200.0, 250.0, 1.2]),
        "goal_pose": np.array([300.0, 240.0, 0.5]),
        "pos_agent": np.array([180.0, 260.0]),
        "vel_agent": np.array([40.0, -20.0]),
        "coverage": 0.2,
        "max_coverage": 0.4,
        "elapsed_steps": 150,
    }
    first = flat_features(info, 600)
    assert first.shape == (OBS_DIM,)
    np.testing.assert_array_equal(first[:15], planner_features(info, None, False, 600)[:15])
    np.testing.assert_allclose(first[15:17], [0.2, -0.1])  # velocity, world frame, / 200
    np.testing.assert_allclose(first[19:], [0.0, 0.0])  # no previous action yet
    later = flat_features(info, 600, last_action=[0.5, -3.0])
    np.testing.assert_allclose(later[19:], [0.5, -1.0])  # clipped to the action range
    # The action is in the world frame too, whatever the T's orientation.
    np.testing.assert_allclose(decode_flat_action([1.0, -0.5], info), [180.0 + ACTION_SCALE, 235.0])


def test_env_and_agent_feed_back_the_previous_action():
    env = FlatEnv(max_episode_steps=5)
    obs, _ = env.reset(seed=0)
    assert obs[19:].tolist() == [0.0, 0.0]
    obs, *_ = env.step(np.array([0.3, -0.7], dtype=np.float32))
    np.testing.assert_allclose(obs[19:], [0.3, -0.7], atol=1e-6)
    obs, _ = env.reset(seed=1)
    assert obs[19:].tolist() == [0.0, 0.0]
    env.close()


def test_flat_timeout_reward_is_best_coverage():
    env = FlatEnv(
        max_episode_steps=2, reward={"time": 0.0, "shaping": 0.0, "approach": 0.0, "goal": 0.0}
    )
    env.reset(seed=1)
    env.step(np.zeros(2))
    _, reward, done, _, info = env.step(np.zeros(2))
    assert done and reward == pytest.approx(5.0 * info["max_coverage"])
    env.close()


def test_train_and_run_flat_agent(tmp_path):
    run_dir = train(
        parse_args(
            [
                "--timesteps=256",
                "--n-envs=1",
                "--eval-freq=128",
                "--eval-episodes=1",
                "--final-eval-episodes=1",
                "--max-episode-steps=30",
                f"--checkpoint-dir={tmp_path}",
                "--run-name=tiny",
            ]
        )
    )
    for name in ("final_model.zip", "phases.csv", "eval.csv", "episodes.csv"):
        assert (run_dir / name).is_file()
    env = make_env(max_episode_steps=10)
    agent = registry.build_agent(
        env, agent="neural_flat", agent_kwargs={"checkpoint": run_dir / "final_model.zip"}
    )
    assert isinstance(agent, NeuralFlatAgent) and agent.max_episode_steps == 30
    assert run_episode(env, agent, seed=0).steps == 10
    env.close()

    # A model from before the world-frame layout (same input count) is refused.
    config = run_dir / "config.json"
    saved = json.loads(config.read_text())
    del saved["task"]["flat_version"]
    config.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="observation layout"):
        NeuralFlatAgent(env.observation_space, env.action_space, checkpoint=run_dir)


def test_flat_holding_still_is_never_rewarded():
    env = FlatEnv(max_episode_steps=10, near_start_prob=0.0)
    env.reset(seed=0)
    u = env.env.unwrapped
    u.agent.position = (30.0, 30.0)  # well away from the T
    env._info = {**env._info, "pos_agent": np.array([30.0, 30.0])}
    env.step(np.zeros(2))  # settle
    for _ in range(3):
        _, reward, _, _, _ = env.step(np.zeros(2))  # target = current position
        assert reward == pytest.approx(-0.01, abs=1e-4)
    env.close()


def test_task_return_matches_training_rewards():
    # The outcome-only task return equals the reward each training env paid,
    # so evaluation scores both structures on the reward they trained on.
    from cs5446_project.planner_env import PlannerEnv, goal_potential, task_return

    for env in (
        FlatEnv(max_episode_steps=40, reward={"approach": 0.0}),
        PlannerEnv(worker="scripted", max_episode_steps=40),
    ):
        _, _ = env.reset(seed=4)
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
