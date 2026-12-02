import numpy as np
import pytest
import torch

from cs5446_project import registry
from cs5446_project.commands import GOAL_POSE, MacroCommand, subgoal_for
from cs5446_project.env import Pose, make_env
from cs5446_project.rl import features as F
from cs5446_project.rl.buffers import ChildBuffer, ParentBuffer
from cs5446_project.rl.hrl import HRLConfig, HRLTrainer, heuristic_parent
from cs5446_project.rl.td3 import TD3, TD3Config


def test_child_action_target_roundtrip():
    s = torch.tensor([[100.0, 200.0, 0.0, 0.0, 250.0, 260.0, 0.7]])
    a = torch.tensor([[0.3, -0.8]])
    torch.testing.assert_close(F.action_from_target(s, F.child_target(s, a)), a, atol=1e-4, rtol=0)


@pytest.mark.parametrize("command", list(MacroCommand)[:26])
def test_parent_action_box_contains_macro_commands(command):
    pose = Pose(300.0, 200.0, 1.0)
    a = torch.as_tensor(command.delta / F.SUBGOAL_SCALE.numpy(), dtype=torch.float32)
    got = F.subgoal_from_action(torch.as_tensor(pose.to_array(), dtype=torch.float32), F.GOAL, a)
    want = subgoal_for(command, pose, GOAL_POSE)
    np.testing.assert_allclose(got.numpy(), want.to_array(), atol=1e-3)


def test_pose_cost_zero_at_goal_and_positive_elsewhere():
    assert F.pose_cost(F.GOAL, F.GOAL).item() == pytest.approx(0.0)
    assert F.pose_cost(F.GOAL + torch.tensor([30.0, 0.0, 0.0]), F.GOAL).item() > 0.5


def test_td3_fits_a_simple_target():
    torch.manual_seed(0)
    agent = TD3(3, 1, TD3Config(gamma=0.0, hidden=32))
    obs = torch.randn(256, 3)
    act = torch.rand(256, 1) * 2 - 1
    rew = -((act.squeeze(-1) - obs[:, 0].tanh()) ** 2)  # best action is tanh(obs[0])
    first = agent.update(obs, act, rew, obs, torch.zeros(256))["critic_loss"]
    for _ in range(300):
        info = agent.update(obs, act, rew, obs, torch.zeros(256))
    assert info["critic_loss"] < first
    clone = TD3.from_state_dict(agent.state_dict())
    np.testing.assert_allclose(clone.act(np.ones(3)), agent.act(np.ones(3)), atol=1e-6)


def _window(n=5):
    states = np.zeros((n + 1, 7), np.float32)
    states[:, 4] = np.linspace(100, 140, n + 1)  # the T slides right
    return states, np.zeros((n, 2), np.float32)


def test_child_buffer_reward_and_hindsight():
    buf = ChildBuffer(100)
    states, acts = _window()
    goal = np.array([300.0, 0.0, 0.0], np.float32)
    buf.add_window(states, acts, goal, done=True)
    b = buf.sample(32, p_her=0.0)
    np.testing.assert_allclose(b["g"].numpy(), np.tile(goal, (32, 1)))
    expected = -F.pose_cost(F.block_pose(b["sn"]), b["g"])
    torch.testing.assert_close(b["rew"], expected)
    hind = buf.sample(64, p_her=1.0)["g"].numpy()
    reached = states[1:, 4:7]
    assert all(any(np.allclose(h, r) for r in reached) for h in hind)
    assert buf.done[:5].tolist() == [0, 0, 0, 0, 1]


def test_parent_buffer_roundtrip():
    buf = ParentBuffer(10, c=5)
    states, acts = _window(3)  # a short window (episode ended early)
    buf.add(states, acts, np.array([0.1, 0.2, 0.3], np.float32), 1.5, False)
    b = buf.sample(4)
    assert b["seq_s"].shape == (4, 6, 7) and b["mask"].sum(-1).tolist() == [3.0] * 4
    np.testing.assert_allclose(b["a"][0].numpy(), [0.1, 0.2, 0.3])


def _tiny_cfg(relabel, **kw):
    return HRLConfig(
        c=4, total_steps=240, start_steps=40, relabel=relabel, batch=16, eval_every=10_000,
        eval_episodes=1, critic_warmup=5, test_prob=0.9, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("relabel", ["none", "hiro", "hac"])
def test_trainer_smoke(tmp_path, relabel):
    trainer = HRLTrainer(_tiny_cfg(relabel), tmp_path, log=lambda *_: None)
    trainer.train()
    trainer.close()
    assert (tmp_path / "last.pt").exists() and (tmp_path / "log.jsonl").exists()
    assert len(trainer.cbuf) > 0 and len(trainer.pbuf) > 0
    if relabel == "hac":  # hindsight action transitions double the parent data
        assert len(trainer.pbuf) % 2 == 0


def test_hiro_relabel_prefers_the_subgoal_the_child_followed(tmp_path):
    trainer = HRLTrainer(_tiny_cfg("hiro", hiro_candidates=0), tmp_path, log=lambda *_: None)
    n, c = 8, trainer.cfg.c
    pose0 = torch.tensor([200.0, 200.0, 0.2]).expand(n, 3)
    s = torch.zeros(n, c + 1, 7)
    s[..., 4:7] = pose0[:, None]
    s[..., 0:2] = torch.tensor([150.0, 200.0])
    s[:, -1, 4:7] = pose0 + torch.tensor([40.0, -20.0, 0.1])  # where the T ended up
    achieved = F.action_from_displacement(s[:, -1, 4:7] - pose0)
    sub = F.subgoal_from_action(pose0, F.GOAL.expand(n, 3), achieved)
    with torch.no_grad():  # low-level actions the current child takes when pursuing `sub`
        seq_a = trainer.child.actor(F.child_features(s[:, :c], sub[:, None].expand(n, c, 3)))
    wrong = -achieved
    batch = {
        "a": wrong, "s0": s[:, 0], "sc": s[:, -1], "seq_s": s, "seq_a": seq_a, "mask": torch.ones(n, c),
    }  # fmt: skip
    out = trainer._hiro_relabel(batch)
    torch.testing.assert_close(out, achieved)
    trainer.close()


def test_learned_agents_run_from_checkpoint(tmp_path):
    trainer = HRLTrainer(_tiny_cfg("none"), tmp_path, log=lambda *_: None)
    trainer.save("p.pt")
    trainer.close()
    from cs5446_project.rollout import run_episode

    env = make_env(max_episode_steps=10, render_mode=None)
    hrl = registry.build_agent(
        env, agent="hrl", agent_kwargs={"checkpoint": str(tmp_path / "p.pt"), "c": 4}
    )
    assert run_episode(env, hrl, seed=0).steps == 10
    hier = registry.build_agent(
        env, agent="hierarchical", planner="greedy", worker="td3",
        worker_kwargs={"checkpoint": str(tmp_path / "p.pt")},
    )  # fmt: skip
    assert run_episode(env, hier, seed=0).steps == 10
    env.close()


def test_heuristic_parent_points_at_goal():
    state = np.array([0, 0, 0, 0, 100.0, 100.0, 0.0], np.float32)
    a = heuristic_parent(state)
    assert a[0] > 0 and a[1] > 0 and a[2] > 0 and np.abs(a).max() <= 1.0


@pytest.mark.parametrize("power", [1.0, 2.0])
def test_action_curve_roundtrip_and_resolution(power):
    s = torch.tensor([[100.0, 200.0, 0.0, 0.0, 250.0, 260.0, 0.7]])
    a = torch.tensor([[0.3, -0.8]])
    back = F.action_from_target(s, F.child_target(s, a, power), power)
    torch.testing.assert_close(back, a, atol=1e-4, rtol=0)
    small = F.child_target(s, torch.tensor([[0.1, 0.0]]), power) - s[:, :2]
    assert small.norm().item() == pytest.approx(5.0 * (0.1 if power == 2.0 else 1.0), abs=1e-3)


def test_reached_and_reach_bonus():
    pose = torch.tensor([[100.0, 100.0, 0.0], [100.0, 100.0, 0.0]])
    target = torch.tensor([[103.0, 100.0, 0.02], [110.0, 100.0, 0.0]])
    assert F.reached(pose, target).tolist() == [True, False]
    buf = ChildBuffer(10)
    states, acts = _window(2)
    states[:, 4:7] = torch.tensor([100.0, 100.0, 0.0]).numpy()
    buf.add_window(states, acts, np.array([103.0, 100.0, 0.0], np.float32), done=False)
    plain, bonus = buf.sample(4), buf.sample(4, reach_bonus=2.0)
    torch.testing.assert_close(bonus["rew"] - plain["rew"], torch.full((4,), 2.0))
    # 3 px off: inside the 5 px tier, outside a 2 px tier.
    two = buf.sample(4, reach_bonus=2.0, tiers=((5.0, 3.0), (2.0, 1.5)))
    torch.testing.assert_close(two["rew"] - plain["rew"], torch.full((4,), 2.0))


def test_precision_benchmark_runs():
    from cs5446_project.rl import child as ch

    res = ch.evaluate_precision(lambda state, goal, t: state[0:2], n_windows=3, c=3)
    assert set(res) == {
        "within_tol",
        "within_success_tol",
        "mean_pos_err",
        "median_pos_err",
        "mean_ang_err_deg",
        "frac_worse",
    }


def test_act_power_mismatch_is_rejected(tmp_path):
    trainer = HRLTrainer(_tiny_cfg("none"), tmp_path, log=lambda *_: None)
    trainer.save("p.pt")
    trainer.close()
    with pytest.raises(ValueError):
        HRLTrainer(_tiny_cfg("none", act_power=2.0), tmp_path / "x", init=tmp_path / "p.pt")


def test_dense_reward_adds_progress():
    buf = ChildBuffer(10)
    states, acts = _window(2)
    states[:, 4] = [100.0, 110.0, 120.0]  # the T moves 10 px per step toward the subgoal
    buf.add_window(states, acts, np.array([130.0, 0.0, 0.0], np.float32), done=False)
    dense = buf.sample(8, dense=2.0)
    before = F.pose_cost(F.block_pose(dense["s"]), dense["g"])
    after = F.pose_cost(F.block_pose(dense["sn"]), dense["g"])
    assert (before - after > 0).all()  # every sampled step moves toward the subgoal
    torch.testing.assert_close(dense["rew"], -after + 2.0 * (before - after))


def test_reach_tiers_cli_parsing():
    import argparse

    from cs5446_project.rl.__main__ import _tiers

    ns = argparse.Namespace(reach_tiers="5:3,2:1.5,1:0.75", reach_fine=False)
    assert _tiers(ns) == ((5.0, 3.0), (2.0, 1.5), (1.0, 0.75))
    assert _tiers(argparse.Namespace(reach_tiers=None, reach_fine=True)) == ((5.0, 3.0), (2.0, 1.5))
    with pytest.raises(ValueError):
        _tiers(argparse.Namespace(reach_tiers="5:0", reach_fine=False))


def test_td3_device_handling(tmp_path):
    from cs5446_project.rl.td3 import load_policy, resolve_device, save_policy

    assert resolve_device("cpu").type == "cpu" and resolve_device("auto").type in ("cpu", "cuda")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agent = TD3(3, 1, TD3Config(hidden=16), device=dev)
    obs = torch.randn(32, 3)  # batches stay on the CPU; update/pi move them
    agent.update(obs, torch.rand(32, 1), torch.randn(32), obs, torch.zeros(32))
    assert agent.act(np.ones(3)).shape == (1,) and agent.pi(obs).device == obs.device
    save_policy(tmp_path / "p.pt", child=agent.state_dict())
    blob = load_policy(tmp_path / "p.pt")["child"]
    assert all(v.device.type == "cpu" for v in blob["actor"].values())
    assert TD3.from_state_dict(blob, dev).device.type == dev


def test_trainer_with_custom_architecture(tmp_path):
    cfg = _tiny_cfg(
        "none", hidden=32, layers=1, dense_weight=1.0, reach_tiers=((5.0, 3.0), (1.0, 0.5))
    )
    trainer = HRLTrainer(cfg, tmp_path, log=lambda *_: None)
    trainer.train()
    assert trainer.child.cfg.hidden == 32 and trainer.parent.cfg.layers == 1
    trainer.close()
