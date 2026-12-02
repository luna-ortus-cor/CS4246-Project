import numpy as np
import pytest

from cs5446_project import registry
from cs5446_project.commands import MacroCommand, subgoal_for
from cs5446_project.env import Pose, make_env, wrap_angle
from cs5446_project.rollout import evaluate, run_episode


@pytest.fixture
def env():
    env = make_env(max_episode_steps=20)
    yield env
    env.close()


def test_info_has_pose_fields(env):
    _, info = env.reset(seed=0)
    for key in ["block_pose", "goal_pose", "pose_error", "coverage", "pose_success"]:
        assert key in info


def test_block_at_goal_is_success(env):
    env.reset(seed=0)
    u = env.unwrapped
    u.block.angle, u.block.position = np.pi / 4, (256, 256)
    _, _, terminated, _, info = env.step(np.array([50.0, 50.0]))
    assert terminated and info["is_success"] and info["pose_success"]


def test_subgoal_and_angle_wrap():
    goal = Pose(500, 500, 3.0)
    assert subgoal_for(MacroCommand.RIGHT, Pose(0, 0, 0), goal).x == pytest.approx(60.0)
    assert -np.pi <= subgoal_for(MacroCommand.CW, Pose(0, 0, 3.1), goal).theta < np.pi
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)


@pytest.mark.parametrize("agent", ["random", "hierarchical"])
def test_agents_run_and_are_seeded(env, agent):
    a = registry.build_agent(env, agent=agent)
    r1 = run_episode(env, a, seed=3, record_transitions=True)
    r2 = run_episode(env, a, seed=3, record_transitions=True)
    assert r1.steps == 20 and len(r1.transitions) == 20
    np.testing.assert_allclose(r1.transitions[-1]["action"], r2.transitions[-1]["action"])


def test_evaluate_summary(env):
    summary, results = evaluate(env, registry.build_agent(env), n_episodes=2)
    assert summary["episodes"] == 2 and len(results) == 2


def test_unknown_obs_type_rejected():
    with pytest.raises(ValueError):
        make_env(obs_type="rgb")


def _t_vertices(env):
    block = env.unwrapped.block
    return np.array([block.local_to_world(v) for s in block.shapes for v in s.get_vertices()])


@pytest.mark.parametrize("contain_block", [True, False])
def test_pushing_into_wall(contain_block):
    # Upside-down T just below the top wall, pusher driven into the wall.
    env = make_env(max_episode_steps=1000, contain_block=contain_block)
    env.reset(options={"reset_to_state": [256, 150, 256, 100, np.pi]})
    lowest = np.inf
    for _ in range(60):
        env.step(np.array([256.0, 0.0]))
        lowest = min(lowest, _t_vertices(env).min())
    env.close()
    # The wall's inner face is at 7 px; allow 3 px of solver overlap.
    if contain_block:
        assert lowest > 4.0
    else:
        assert lowest < 0.0  # documents the original gym-pusht behaviour


def test_scripted_agent_solves_episode():
    env = make_env(max_episode_steps=300)
    agent = registry.build_agent(env, agent="scripted")
    assert run_episode(env, agent, seed=10_000).success
    env.close()


def test_scripted_worker_runs_in_hierarchy(env):
    agent = registry.build_agent(env, agent="hierarchical", worker="scripted")
    assert run_episode(env, agent, seed=0).steps == 20


def test_control_hz():
    env = make_env(control_hz=50, max_episode_steps=5)
    assert env.unwrapped.control_hz == 50 and env.metadata["render_fps"] == 50
    env.close()
    with pytest.raises(ValueError):
        make_env(control_hz=30)
