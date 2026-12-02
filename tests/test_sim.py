import numpy as np
import pytest

from cs5446_project.env import make_env
from cs5446_project.sim import STATE_DIM, SimState, Simulator


@pytest.fixture
def world():
    env = make_env(render_mode=None)
    env.reset(seed=3)
    sim = Simulator(env)
    yield env, sim
    sim.close()
    env.close()


def test_state_array_roundtrip(world):
    env, _ = world
    s = SimState.from_env(env)
    arr = s.to_array()
    assert arr.shape == (STATE_DIM,)
    np.testing.assert_allclose(SimState.from_array(arr).to_array(), arr)


def test_restore_is_exact(world):
    env, sim = world
    s = SimState.from_env(env)
    sim.restore(s)
    np.testing.assert_allclose(sim.snapshot().to_array(), s.to_array(), atol=1e-9)


def test_rollout_is_repeatable_and_matches_env(world):
    env, sim = world
    rng = np.random.default_rng(0)
    # Drive the live env so the pusher moves and touches the T.
    start = SimState.from_env(env)
    actions = np.array(start.block_pos) + rng.normal(0, 30, size=(12, 2))
    r1 = sim.rollout(start, actions)
    r2 = sim.rollout(start, actions)
    np.testing.assert_allclose(r1.block_poses, r2.block_poses, atol=1e-2)
    for a in actions:
        env.step(a)
    np.testing.assert_allclose(r1.block_poses[-1], SimState.from_env(env).block_pose, atol=1e-2)
    np.testing.assert_allclose(r1.agent_pos[-1], SimState.from_env(env).agent_pos, atol=1e-2)


def test_contact_flag_set_only_when_touching(world):
    env, sim = world
    s = SimState.from_env(env)
    far = sim.rollout(s, np.tile([480.0, 480.0], (3, 1)))  # pusher drifts away from the T
    assert far.contact.sum() == 0
    block = np.array(s.block_pos)
    # Push straight at the T's origin from where the pusher is.
    toward = sim.rollout(s, np.tile(block, (25, 1)))
    assert toward.contact.sum() > 0


def test_cem_worker_runs_in_hierarchy():
    from cs5446_project import registry
    from cs5446_project.rollout import run_episode

    env = make_env(max_episode_steps=12, render_mode=None)
    agent = registry.build_agent(
        env,
        agent="hierarchical",
        planner="greedy",
        worker="cem",
        worker_kwargs={"horizon": 4, "samples": 8, "elites": 2, "iters": 1},
    )
    assert run_episode(env, agent, seed=0).steps == 12
    env.close()
