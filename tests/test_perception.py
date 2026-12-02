import numpy as np
import pytest

from cs5446_project.agents.base import Planner
from cs5446_project.agents.hierarchical import HierarchicalAgent
from cs5446_project.agents.random_agents import RandomWorker
from cs5446_project.commands import MacroCommand
from cs5446_project.env import make_env, wrap_angle
from cs5446_project.perception import PixelPerception, is_image_space


@pytest.fixture
def pixel_env():
    env = make_env(obs_type="pixels", image_size=512, random_goal=True, max_episode_steps=50)
    yield env
    env.close()


def _assert_close(perceived: dict, info: dict, pos_tol: float, angle_tol_deg: float):
    for key in ("block_pose", "goal_pose"):
        est, true = perceived[key], info[key]
        assert np.hypot(*(est[:2] - true[:2])) < pos_tol, key
        assert abs(np.rad2deg(wrap_angle(est[2] - true[2]))) < angle_tol_deg, key
    assert np.hypot(*(perceived["pos_agent"] - info["pos_agent"])) < pos_tol


def test_perception_matches_true_state(pixel_env):
    rng = np.random.default_rng(0)
    for seed in range(3):
        obs, info = pixel_env.reset(seed=seed)
        perception = PixelPerception()
        _assert_close(perception.observe(obs), info, pos_tol=1.0, angle_tol_deg=1.0)
        # Drive the pusher into the T so the two overlap in the frame.
        for _ in range(15):
            target = info["block_pose"][:2] + rng.normal(0.0, 20.0, size=2)
            obs, _, _, _, info = pixel_env.step(target)
            _assert_close(perception.observe(obs), info, pos_tol=1.0, angle_tol_deg=1.0)


def test_perception_at_gym_pusht_default_size():
    env = make_env(obs_type="pixels", random_goal=True)
    obs, info = env.reset(seed=1)
    assert obs.shape == (96, 96, 3)
    _assert_close(PixelPerception().observe(obs), info, pos_tol=3.0, angle_tol_deg=3.0)
    env.close()


def test_reset_frame_shows_random_goal(pixel_env):
    obs, _ = pixel_env.reset(seed=4)
    np.testing.assert_array_equal(obs, pixel_env.unwrapped._render())


def test_image_space_detection(pixel_env):
    assert is_image_space(pixel_env.observation_space)
    state_env = make_env(obs_type="state")
    assert not is_image_space(state_env.observation_space)
    state_env.close()


class _RecordingPlanner(Planner):
    def __init__(self):
        self.seen: list[dict] = []

    def plan(self, obs, info):
        self.seen.append(info)
        return MacroCommand.RIGHT


def test_hierarchical_agent_plans_from_pixels(pixel_env):
    planner = _RecordingPlanner()
    agent = HierarchicalAgent(
        pixel_env.observation_space,
        pixel_env.action_space,
        planner,
        RandomWorker(pixel_env.action_space),
        max_steps_per_command=2,
    )
    obs, info = pixel_env.reset(seed=0)
    agent.reset(0)
    for _ in range(4):
        obs, _, _, _, info = pixel_env.step(agent.act(obs, info))
    # The planner only ever sees what was read off the frame.
    assert len(planner.seen) == 2
    assert all(
        set(seen) == {"block_pose", "goal_pose", "pos_agent", "vel_agent"} for seen in planner.seen
    )
    assert "perceived_block_pose" in agent.step_info()
