import json

import numpy as np
import pytest

from cs5446_project import registry
from cs5446_project.agents.base import Worker
from cs5446_project.agents.neural_planner import NeuralPlanner
from cs5446_project.agents.neural_worker import NeuralWorker, resolve_component
from cs5446_project.commands import (
    DONE_LOOSE,
    STEPS_PER_COMMAND,
    TRANSLATE_STEP,
    MacroCommand,
    command_done,
)
from cs5446_project.env import Pose, make_env, wall_clearance
from cs5446_project.planner_env import (
    N_COMMANDS,
    OBS_DIM,
    PlannerEnv,
    goal_potential,
    planner_features,
)
from cs5446_project.rollout import run_episode
from cs5446_project.train_macro import parse_args, train
from cs5446_project.worker_env import (
    COST_POS,
    MAX_ACTION_SCALE,
    MIN_ACTION_SCALE,
    WORKER_VERSIONS,
    WorkerEnv,
    action_scale,
    command_cost,
    decode_action,
    worker_features,
)
from cs5446_project.worker_env import OBS_DIM as WORKER_OBS_DIM


def test_worker_env_api():
    env = WorkerEnv(max_steps_per_command=5)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (WORKER_OBS_DIM,) and obs.dtype == np.float32
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and info["kind"] in ("translate", "rotate", "both")
        if terminated or truncated:
            break
    assert terminated or truncated
    assert isinstance(info["touched"], bool)
    env.close()


def test_command_cost_dead_zones_mirror_command_done():
    sub = Pose(100.0, 100.0, 0.0)
    # A translation counts its along-direction error in full...
    assert command_cost([80.0, 100.0, 0.0], sub, MacroCommand.RIGHT) == pytest.approx(2.0)
    # ...but drift across it, and turning, only beyond command_done's loose tolerances.
    drifted = [80.0, 100.0 + DONE_LOOSE[0] - 1, DONE_LOOSE[1] - 0.01]
    assert command_cost(drifted, sub, MacroCommand.RIGHT) == pytest.approx(2.0)
    beyond = [80.0, 100.0 + DONE_LOOSE[0] + 5, 0.0]
    assert command_cost(beyond, sub, MacroCommand.RIGHT) == pytest.approx(2.0 + 5 / COST_POS)
    # A rotating command counts its angle in full; a pure rotation ignores small slides.
    turned = [100.0, 100.0, np.deg2rad(6.0)]
    assert command_cost(turned, sub, MacroCommand.RIGHT_CW) == pytest.approx(1.0)
    slid = [100.0 + DONE_LOOSE[0] - 1, 100.0, np.deg2rad(6.0)]
    assert command_cost(slid, sub, MacroCommand.CW) == pytest.approx(1.0)


def test_commands_are_sampled_like_a_planner_issues_them():
    env = WorkerEnv(greedy_prob=1.0, wall_start_prob=1.0, commands_per_reset=1)
    capped = 0
    for seed in range(20):
        env.reset(seed=seed)
        block = Pose.from_array(env._info["block_pose"])
        assert not command_done(env.command, block, env.subgoal)  # no free successes
        assert wall_clearance(env.env.unwrapped, env.subgoal.to_array()) >= 3.0
        err = block.error_to(env.subgoal)
        capped += np.hypot(err[0], err[1]) < 0.99 * TRANSLATE_STEP
    # The virtual goal is near the T, so many commands are capped short of a full move.
    assert capped >= 5
    env.close()


# T rotated 90 deg: world +x is the T's -y axis.
_ROTATED = {
    "block_pose": np.array([200.0, 200.0, np.pi / 2]),
    "pos_agent": np.array([100.0, 150.0]),
    "vel_agent": np.array([40.0, 0.0]),
}


@pytest.mark.parametrize(
    ("frame", "offset_vel", "error", "command"),
    [
        ("t", [-0.5, 1.0, 0.0, -0.2], [0.0, -1.0], [0.0, -1.0, 1.0]),
        ("world", [-1.0, -0.5, 0.2, 0.0], [1.0, 0.0], [1.0, 0.0, 1.0]),
    ],
)
def test_worker_sees_its_frame(frame, offset_vel, error, command):
    f = worker_features(_ROTATED, Pose(260.0, 200.0, np.pi / 2), MacroCommand.RIGHT_CW, frame)
    assert f.shape == (WORKER_OBS_DIM,)
    np.testing.assert_allclose(f[0:4], offset_vel, atol=1e-6)  # pusher offset, velocity
    np.testing.assert_allclose(f[4:6], error, atol=1e-6)  # 60 px = one command step
    np.testing.assert_allclose(f[10:13], command, atol=1e-6)  # direction, rotation sign
    np.testing.assert_allclose(f[15:17], [0.0, 1.0], atol=1e-6)  # the T's world angle, both


@pytest.mark.parametrize("seed", range(5))
def test_t_frame_follows_the_t(seed):
    # The T-frame push along +x / +y moves the pusher along the physics body's own axes.
    env = make_env()
    _, info = env.reset(seed=seed)
    block = env.unwrapped.block
    info = {**info, "pos_agent": np.array([256.0, 256.0])}  # away from the workspace edge
    for local in ((1.0, 0.0), (0.0, 1.0)):
        axis = np.subtract(block.local_to_world(local), block.local_to_world((0.0, 0.0)))
        push = decode_action([*local, 1.0], info, "t") - info["pos_agent"]
        np.testing.assert_allclose(push, MAX_ACTION_SCALE * axis, atol=1e-6)
    env.close()


def test_worker_chooses_its_push_size():
    # Log-spaced from the smallest to the largest push, whatever the T's error.
    assert action_scale(-1.0) == pytest.approx(MIN_ACTION_SCALE)
    assert action_scale(1.0) == pytest.approx(MAX_ACTION_SCALE)
    assert action_scale(0.0) == pytest.approx(np.sqrt(MIN_ACTION_SCALE * MAX_ACTION_SCALE))
    assert action_scale(5.0) == pytest.approx(MAX_ACTION_SCALE)  # clipped
    # T frame: rotated 90 deg, the T's +x axis is world +y. World frame: as given.
    info = {"pos_agent": np.array([200.0, 200.0]), "block_pose": np.array([0.0, 0.0, np.pi / 2])}
    np.testing.assert_allclose(
        decode_action([1.0, 0.0, 1.0], info, "t"), [200.0, 200.0 + MAX_ACTION_SCALE], atol=1e-9
    )
    np.testing.assert_allclose(
        decode_action([0.5, 0.0, -1.0], info, "t"), [200.0, 200.0 + MIN_ACTION_SCALE / 2], atol=1e-9
    )
    np.testing.assert_allclose(
        decode_action([1.0, 0.0, 1.0], info, "world"), [200.0 + MAX_ACTION_SCALE, 200.0], atol=1e-9
    )
    with pytest.raises(ValueError, match="frame"):
        decode_action([1.0, 0.0, 1.0], info, "block")


def test_info_tracks_time_and_best_coverage():
    env = make_env(max_episode_steps=10)
    _, info = env.reset(seed=0)
    assert info["elapsed_steps"] == 0 and info["max_coverage"] == info["coverage"]
    for k in range(1, 4):
        _, _, _, _, info = env.step(env.action_space.sample())
        assert info["elapsed_steps"] == k and info["max_coverage"] >= info["coverage"]
    env.close()


def test_planner_features_layout():
    info = {
        "block_pose": np.array([200.0, 250.0, 0.5]),
        "goal_pose": np.array([300.0, 250.0, 0.5]),
        "pos_agent": np.array([180.0, 250.0]),
        "coverage": 0.2,
        "max_coverage": 0.4,
        "elapsed_steps": 150,
    }
    first = planner_features(info, None, False, 600)
    assert first.shape == (OBS_DIM,) and N_COMMANDS == 26
    assert first[-N_COMMANDS:].sum() == 0  # no previous command yet
    np.testing.assert_allclose(first[:2], [1.0, 0.0])  # goal 100 px to the right
    assert first[14] == pytest.approx(0.75)  # time left
    later = planner_features(info, MacroCommand.CCW, True, 600)
    assert later[-N_COMMANDS + MacroCommand.CCW.index] == 1.0 and later[15] == 1.0
    # Fixed units (30 px, 20 deg), whatever the command sizes.
    assert goal_potential(info) == pytest.approx(-100.0 / 30.0)


def test_planner_env_runs_commands_like_the_agent():
    env = PlannerEnv(worker="scripted", max_episode_steps=60)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and env.max_steps_per_command == STEPS_PER_COMMAND
    done = False
    while not done:
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and not truncated
        assert 1 <= info["command_steps"] <= STEPS_PER_COMMAND
        # A command ends early only when command_done holds.
        assert info["reached"] or info["command_steps"] == STEPS_PER_COMMAND or done
    assert info["elapsed_steps"] == 60 or info["is_success"]
    env.close()


def test_planner_reward_terms():
    # Only the timeout term: the reward is 5 x best coverage.
    env = PlannerEnv(
        worker="scripted", max_episode_steps=3, reward={"time": 0.0, "shaping": 0.0, "goal": 0.0}
    )
    env.reset(seed=0)
    _, reward, done, _, info = env.step(0)
    assert done and not info["is_success"]
    assert reward == pytest.approx(5.0 * info["max_coverage"])
    # Only the goal term: a goal on top of the T is reached on the first step.
    env = PlannerEnv(worker="scripted", reward={"time": 0.0, "shaping": 0.0, "timeout": 0.0})
    env.reset(seed=0)
    _, start = env.env.reset(seed=0)
    env._info = start
    env.env.unwrapped.goal_pose = start["block_pose"].copy()
    _, reward, done, _, info = env.step(MacroCommand.CW.index)
    assert done and info["is_success"] and reward == pytest.approx(10.0)
    env.close()


class _StillWorker(Worker):
    """Holds the pusher where it is, so the T never moves."""

    def act(self, obs, info, command, subgoal):
        return np.asarray(info["pos_agent"], dtype=np.float32)


def test_do_nothing_decisions_are_never_rewarded():
    # A planner that issues commands achieving nothing must not gain from the
    # shaping term: each such decision costs exactly its time.
    env = PlannerEnv(worker=_StillWorker(make_env().action_space), max_steps_per_command=3)
    env.reset(seed=0)
    env.env.unwrapped.agent.position = (30.0, 30.0)  # well away from the T
    env._info = {**env._info, "pos_agent": np.array([30.0, 30.0])}
    for _ in range(5):
        _, reward, done, _, info = env.step(MacroCommand.CW.index)
        assert reward == pytest.approx(-0.01 * info["command_steps"], abs=1e-6)
        assert not done
    env.close()


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("macro")
    args = parse_args(
        [
            "--worker-steps=4096",
            "--planner-env-steps=300",
            "--worker-envs=2",
            "--planner-envs=2",
            "--planner-n-steps=8",
            "--worker-checkpoint-freq=2048",
            "--eval-episodes=1",
            "--max-episode-steps=40",
            f"--checkpoint-dir={out}",
            "--run-name=tiny",
        ]
    )
    return train(args)


def test_train_writes_both_phases_and_evaluation(tiny_run):
    for name in ("phases.csv", "eval.csv", "episodes.csv", "worker/final_model.zip"):
        assert (tiny_run / name).is_file()
    # Periodic worker checkpoints, so an interrupted run keeps its progress.
    assert (tiny_run / "worker" / "ckpt_2048_steps.zip").is_file()
    planner_steps = int((tiny_run / "planner" / "env_steps.txt").read_text())
    assert 300 <= planner_steps < 300 + 2 * STEPS_PER_COMMAND
    modes = [line.split(",")[0] for line in (tiny_run / "eval.csv").read_text().splitlines()[1:]]
    assert modes == ["deterministic", "sampled"]
    task = json.loads((tiny_run / "planner" / "config.json").read_text())["task"]
    assert task["worker_checkpoint"] == str(tiny_run / "worker" / "final_model.zip")


def test_trained_hierarchy_runs_from_the_cli_defaults(tiny_run):
    assert resolve_component(tiny_run, "planner") == tiny_run / "planner" / "final_model.zip"
    assert resolve_component(tiny_run.parent, "worker") == tiny_run / "worker" / "final_model.zip"
    env = make_env(max_episode_steps=15)
    agent = registry.build_agent(
        env,
        agent="hierarchical",
        planner="neural",
        worker="neural",
        planner_kwargs={"checkpoint": tiny_run},
        worker_kwargs={"checkpoint": tiny_run},
    )
    assert isinstance(agent.planner, NeuralPlanner) and isinstance(agent.worker, NeuralWorker)
    assert agent.planner.max_episode_steps == 40  # read from the run's config.json
    assert run_episode(env, agent, seed=0).steps == 15
    env.close()


def test_workers_from_another_command_interface_are_refused(tiny_run, tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    (old / "final_model.zip").write_bytes((tiny_run / "worker" / "final_model.zip").read_bytes())
    (old / "config.json").write_text(json.dumps({"task": {"obs_dim": 14, "levels": [0]}}))
    with pytest.raises(ValueError, match="command interface"):
        NeuralWorker(make_env().action_space, checkpoint=old)
    # A worker from before the shared features and learned push size (no worker version).
    task = json.loads((tiny_run / "worker" / "config.json").read_text())["task"]
    assert task["worker_version"] == WORKER_VERSIONS["t"]
    del task["worker_version"]
    (old / "config.json").write_text(json.dumps({"task": task}))
    with pytest.raises(ValueError, match="worker_version"):
        NeuralWorker(make_env().action_space, checkpoint=old)


def test_world_frame_hierarchy_loads_in_its_frame(tmp_path):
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
        assert task["worker_version"] == WORKER_VERSIONS["world"]
    worker = NeuralWorker(make_env().action_space, checkpoint=out)
    assert (worker.frame, worker.worker_version) == ("world", "worker-v3")


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        NeuralWorker(make_env().action_space, checkpoint=tmp_path / "nope")
