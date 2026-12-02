"""Two-level hierarchical RL trainer for Push-T with HIRO and HAC relabeling.

The parent picks a relative subgoal pose every `c` env steps (a point in the
continuous box that contains the 26 macro-commands). The child, a
goal-conditioned TD3 policy, pushes the T toward it. Both learn off-policy from
their own replay buffers.

Relabeling modes (`HRLConfig.relabel`):

- `none`: store what happened; the parent trains on stale transitions whose
  child has since changed (the non-stationarity problem).
- `hiro` (Nachum et al. 2018): when a parent batch is sampled, each stored
  subgoal is replaced by the candidate that makes the *current* child most likely
  to have produced the stored low-level actions. Candidates: the original, the
  achieved displacement, and Gaussian samples around it.
- `hac` (Levy et al. 2019, two-level): hindsight action transitions (the parent is
  also trained as if it had asked for the pose the child achieved), hindsight
  goal transitions for the child (subgoal replaced by a pose actually reached),
  and subgoal testing (a fraction of subgoals run without child exploration; if
  the child misses, the parent gets a penalty transition with no bootstrapping).
  The paper's hindsight *goal* transitions for the parent need varying task
  goals; Push-T has one fixed goal, so they do not apply.

Simplifications versus the papers: the child's subgoal is an absolute pose held
fixed for the window (so HIRO's goal-transition function is implicit in the
child's features), and the parent reward is dense (pose-cost progress + success
bonus) rather than the sparse reward of HAC.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from cs5446_project.rl import features as F
from cs5446_project.rl.buffers import ChildBuffer, ParentBuffer
from cs5446_project.rl.child import random_parent_action
from cs5446_project.rl.env import TrainEnv
from cs5446_project.rl.td3 import TD3, TD3Config, load_policy, resolve_device, save_policy


@dataclass
class HRLConfig:
    """Training settings.

    Attributes:
        c: Child steps per parent decision.
        total_steps: Env steps of training.
        start_steps: Env steps before any update; the parent acts randomly until then.
        relabel: `"none"`, `"hiro"` or `"hac"`.
        train_child: Update the child (False freezes it).
        train_parent: Update the parent (False with `parent_policy="random"` trains
            the child alone on random subgoals).
        parent_policy: `"learned"` or `"random"` (random macro-command / box subgoals).
        child_noise: Std of child exploration noise (action units; 1 = 50 px).
        parent_noise: Std of parent exploration noise (action units).
        parent_random_eps: Probability that the parent takes a random action.
        child_utd: Child gradient updates per env step.
        parent_utd: Parent gradient updates per decision.
        batch: Minibatch size.
        p_her: Probability of a hindsight subgoal in child batches; `None` means
            0.5 for `hac` and 0 otherwise.
        hiro_candidates: Gaussian candidates in HIRO's correction (plus 2 fixed).
        hiro_std: Std of those candidates (parent action units).
        test_prob: HAC probability of testing a subgoal.
        test_frac: A tested subgoal passes if the child gets the remaining cost
            below `test_frac` times the starting cost.
        test_penalty: Reward of a failed subgoal test.
        success_bonus: Parent reward bonus on task success.
        critic_warmup: Child critic-only updates before the actor moves (protects a
            behaviour-cloned actor from an untrained critic).
        child_gamma, parent_gamma: Discounts.
        bc_weight: TD3+BC weight on the child actor (needs `bc_data`).
        eval_every: Env steps between evaluations.
        eval_episodes: Episodes per evaluation.
        seed: Master seed.
        buffer: Child buffer capacity.
        act_power: Child action curve exponent (>1 gives finer pushes for small
            actions; see `features.child_target`). Must match the child's checkpoint.
        reach_bonus: Child reward bonus for ending a step within 5 px / 3 deg of
            the subgoal.
        reach_tiers: `(pixels, degrees)` tolerances, each paying `reach_bonus`.
        noise_anneal: Scale child exploration noise with the remaining distance to
            the subgoal, so fine corrections are not drowned out by noise.
        noise_min_frac: Smallest noise scale when annealing.
        dense_weight: Child reward shaping: adds `dense_weight * (pose cost before -
            pose cost after)` per step, a progress term that keeps a gradient alive
            in the last few pixels (where `-cost` is nearly flat).
        hidden, layers: Width and depth of freshly created networks; networks loaded
            from `init` keep the architecture stored in the checkpoint.
        device: `"cpu"`, `"cuda"` or `"auto"` for the TD3 networks (the simulator
            always runs on the CPU, so small networks gain little from a GPU).
    """

    c: int = 20
    total_steps: int = 200_000
    start_steps: int = 5_000
    relabel: str = "none"
    train_child: bool = True
    train_parent: bool = True
    parent_policy: str = "learned"
    child_noise: float = 0.15
    parent_noise: float = 0.3
    parent_random_eps: float = 0.1
    child_utd: float = 0.5
    parent_utd: float = 2.0
    batch: int = 256
    p_her: float | None = None
    hiro_candidates: int = 8
    hiro_std: float = 0.5
    test_prob: float = 0.3
    test_frac: float = 0.5
    test_penalty: float = 4.0
    success_bonus: float = 5.0
    critic_warmup: int = 2_000
    child_gamma: float = 0.98
    parent_gamma: float = 0.99
    bc_weight: float = 0.0
    eval_every: int = 20_000
    eval_episodes: int = 20
    seed: int = 0
    buffer: int = 400_000
    act_power: float = 1.0
    reach_bonus: float = 0.0
    reach_tiers: tuple = ((5.0, 3.0),)
    noise_anneal: bool = False
    noise_min_frac: float = 0.1
    dense_weight: float = 0.0
    hidden: int = 256
    layers: int = 2
    device: str = "cpu"


def heuristic_parent(state: np.ndarray) -> np.ndarray:
    """Hand-coded parent: ask for the biggest step straight toward the goal."""
    pose = torch.as_tensor(state[4:7])
    return F.action_from_displacement(F.GOAL - pose).numpy()


class HRLTrainer:
    """Trains the child and parent jointly (or either alone).

    Args:
        cfg: Settings.
        out_dir: Where logs and checkpoints go.
        init: Optional checkpoint (from `save_policy`) with `child` and/or `parent`
            blobs to start from, e.g. the behaviour-cloned child.
        bc_data: Optional demonstrator data (`collect_bc_data`) for TD3+BC.
        log: Callable for progress messages.
    """

    def __init__(
        self,
        cfg: HRLConfig,
        out_dir: str | Path,
        init: str | Path | None = None,
        bc_data: dict[str, np.ndarray] | None = None,
        log: Callable[[str], None] = print,
    ):
        assert cfg.relabel in ("none", "hiro", "hac"), cfg.relabel
        self.cfg, self.out, self.log = cfg, Path(out_dir), log
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.device = resolve_device(cfg.device)
        arch = {"hidden": cfg.hidden, "layers": cfg.layers}
        self.child = TD3(F.CHILD_DIM, 2, TD3Config(gamma=cfg.child_gamma, **arch), self.device)
        self.parent = TD3(F.PARENT_DIM, 3, TD3Config(gamma=cfg.parent_gamma, **arch), self.device)
        if init is not None:
            blobs = load_policy(init)
            ckpt_power = blobs.get("config", {}).get("act_power", 1.0)
            if ckpt_power != cfg.act_power and "child" in blobs:
                raise ValueError(f"checkpoint act_power={ckpt_power} != config {cfg.act_power}")
            if "child" in blobs:
                self.child = TD3.from_state_dict(blobs["child"], self.device)
                self.child.cfg.gamma = cfg.child_gamma
            if "parent" in blobs:
                self.parent = TD3.from_state_dict(blobs["parent"], self.device)
        self.cbuf = ChildBuffer(cfg.buffer, cfg.seed)
        self.pbuf = ParentBuffer(50_000, cfg.c, cfg.seed)
        self.p_her = cfg.p_her if cfg.p_her is not None else (0.5 if cfg.relabel == "hac" else 0.0)
        self.bc = None
        if bc_data is not None and cfg.bc_weight > 0:
            self.bc = (
                F.child_features(
                    torch.as_tensor(bc_data["state"]), torch.as_tensor(bc_data["subgoal"])
                ),
                torch.as_tensor(bc_data["action"]),
            )
        self.env, self.eval_env = TrainEnv(), TrainEnv()
        self.child_updates = 0
        self.stats = {"hiro_changed": 0.0, "tests": 0, "test_fails": 0}
        self.best = (-1.0, float("inf"))  # (success, final cost) of the best evaluation

    # ------------------------------------------------------------------ acting

    def _parent_action(self, state: np.ndarray, explore: bool, random_phase: bool) -> np.ndarray:
        cfg = self.cfg
        if cfg.parent_policy == "random" or (explore and random_phase):
            return random_parent_action(self.rng)
        if explore and self.rng.random() < cfg.parent_random_eps:
            return random_parent_action(self.rng)
        pf = F.parent_features(torch.as_tensor(state))
        return self.parent.act(pf, cfg.parent_noise if explore else 0.0)

    def _noise(self, state: np.ndarray, subgoal: np.ndarray) -> float:
        """Child exploration noise, shrinking near the subgoal when annealing."""
        cfg = self.cfg
        if not cfg.noise_anneal:
            return cfg.child_noise
        cost = F.pose_cost(torch.as_tensor(state[4:7]), torch.as_tensor(subgoal)).item()
        return cfg.child_noise * float(np.clip(cost, cfg.noise_min_frac, 1.0))

    def _child_step(self, state: np.ndarray, subgoal: np.ndarray, noise: float) -> np.ndarray:
        s, g = torch.as_tensor(state), torch.as_tensor(subgoal)
        a = self.child.act(F.child_features(s, g), noise)
        return a

    # ------------------------------------------------------------------ training

    def train(self) -> None:
        """Runs `cfg.total_steps` env steps of interaction and learning."""
        cfg = self.cfg
        step, ep, t0 = 0, 0, time.time()
        child_debt = parent_debt = 0.0
        next_eval = cfg.eval_every
        self._evaluate_and_log(step, t0)
        while step < cfg.total_steps:
            state = self.env.reset(seed=cfg.seed * 1_000_003 + ep)
            ep += 1
            over = False
            while not over and step < cfg.total_steps:
                random_phase = step < cfg.start_steps
                a_hi = self._parent_action(state, True, random_phase).astype(np.float32)
                testing = (
                    cfg.relabel == "hac"
                    and cfg.train_parent
                    and not random_phase
                    and self.rng.random() < cfg.test_prob
                )
                pose0 = torch.as_tensor(state[4:7])
                subgoal = F.subgoal_from_action(pose0, F.GOAL, torch.as_tensor(a_hi)).numpy()
                states, acts, success = [state], [], False
                for _ in range(cfg.c):
                    a_lo = self._child_step(
                        state, subgoal, 0.0 if testing else self._noise(state, subgoal)
                    )
                    target = F.child_target(
                        torch.as_tensor(state), torch.as_tensor(a_lo), cfg.act_power
                    ).numpy()
                    state, success, truncated = self.env.step(target)
                    states.append(state)
                    acts.append(a_lo)
                    step += 1
                    if step >= cfg.start_steps and cfg.train_child:
                        child_debt += cfg.child_utd
                        while child_debt >= 1.0 and len(self.cbuf) >= cfg.batch:
                            self._child_update()
                            child_debt -= 1.0
                    if success or truncated:
                        over = True
                        break
                self._finish_window(
                    np.asarray(states), np.asarray(acts), a_hi, subgoal, testing, success
                )
                if step >= cfg.start_steps and cfg.train_parent:
                    parent_debt += cfg.parent_utd
                    while parent_debt >= 1.0 and len(self.pbuf) >= cfg.batch:
                        self._parent_update()
                        parent_debt -= 1.0
                if step >= next_eval:
                    next_eval += cfg.eval_every
                    self._evaluate_and_log(step, t0)
        self._evaluate_and_log(step, t0, final=True)

    def _finish_window(self, states, acts, a_hi, subgoal, testing, success) -> None:
        cfg = self.cfg
        pose0, pose_end = torch.as_tensor(states[0, 4:7]), torch.as_tensor(states[-1, 4:7])
        reward = (F.pose_cost(pose0, F.GOAL) - F.pose_cost(pose_end, F.GOAL)).item()
        reward += cfg.success_bonus * float(success)
        if cfg.train_child:
            self.cbuf.add_window(states, acts, subgoal, success)
        if not cfg.train_parent:
            return
        if cfg.relabel != "hac":
            self.pbuf.add(states, acts, a_hi, reward, success)
            return
        sub = torch.as_tensor(subgoal)
        missed = F.pose_cost(pose_end, sub).item() > cfg.test_frac * F.pose_cost(pose0, sub).item()
        failed = testing and missed and not success
        self.stats["tests"] += int(testing)
        self.stats["test_fails"] += int(failed)
        if failed:  # subgoal testing transition: penalty, no bootstrapping
            self.pbuf.add(states, acts, a_hi, -cfg.test_penalty, True)
        else:
            self.pbuf.add(states, acts, a_hi, reward, success)
        a_hind = F.action_from_displacement(pose_end - pose0).numpy()  # hindsight action
        self.pbuf.add(states, acts, a_hind, reward, success)

    # ------------------------------------------------------------------ updates

    def _child_update(self) -> None:
        cfg = self.cfg
        b = self.cbuf.sample(
            cfg.batch, self.p_her, cfg.reach_bonus, cfg.reach_tiers, cfg.dense_weight
        )
        obs, nobs = F.child_features(b["s"], b["g"]), F.child_features(b["sn"], b["g"])
        update_actor = self.child_updates >= cfg.critic_warmup
        self.child.update(obs, b["a"], b["rew"], nobs, b["done"], update_actor=update_actor)
        if self.bc is not None and update_actor:
            self._bc_step()
        self.child_updates += 1

    def _bc_step(self) -> None:
        """Extra gradient step pulling the child actor toward demonstrator actions."""
        i = torch.randint(len(self.bc[0]), (self.cfg.batch,))
        x, y = self.bc[0][i].to(self.device), self.bc[1][i].to(self.device)
        loss = self.cfg.bc_weight * torch.nn.functional.mse_loss(self.child.actor(x), y)
        self.child.opt_a.zero_grad()
        loss.backward()
        self.child.opt_a.step()

    def _parent_update(self) -> None:
        b = self.pbuf.sample(self.cfg.batch)
        a = self._hiro_relabel(b) if self.cfg.relabel == "hiro" else b["a"]
        self.parent.update(
            F.parent_features(b["s0"]), a, b["rew"], F.parent_features(b["sc"]), b["done"]
        )

    @torch.no_grad()
    def _hiro_relabel(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """HIRO off-policy correction: the candidate subgoal the current child best explains.

        For each transition, scores `2 + hiro_candidates` candidate parent actions by the
        squared error between the stored child actions and what the current child
        would do for that candidate along the stored states, and returns the best.
        """
        cfg = self.cfg
        n, c = b["seq_a"].shape[:2]
        k = cfg.hiro_candidates + 2
        pose0, pose_c = F.block_pose(b["s0"]), F.block_pose(b["sc"])
        achieved = F.action_from_displacement(pose_c - pose0)
        around = (achieved[:, None] + cfg.hiro_std * torch.randn(n, cfg.hiro_candidates, 3)).clamp(
            -1.0, 1.0
        )
        cand = torch.cat([b["a"][:, None], achieved[:, None], around], dim=1)  # (n, k, 3)
        sub = F.subgoal_from_action(
            pose0[:, None].expand(n, k, 3), F.GOAL.expand(n, k, 3), cand
        )  # (n, k, 3)
        states = b["seq_s"][:, :c][:, None].expand(n, k, c, 7)
        feats = F.child_features(states, sub[:, :, None].expand(n, k, c, 3))
        err = ((self.child.pi(feats) - b["seq_a"][:, None]) ** 2).sum(-1)  # (n, k, c)
        err = (err * b["mask"][:, None]).sum(-1)
        best = err.argmin(dim=1)
        self.stats["hiro_changed"] = 0.99 * self.stats["hiro_changed"] + 0.01 * float(
            (best != 0).float().mean()
        )
        return cand[torch.arange(n), best]

    # ---------------------------------------------------------------- evaluation

    def evaluate(
        self,
        episodes: int | None = None,
        seed: int = 50_000,
        parent_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> dict[str, float]:
        """Deterministic rollouts on held-out seeds.

        Args:
            episodes: Number of episodes (default `cfg.eval_episodes`).
            seed: Seed of the first episode (disjoint from training seeds).
            parent_fn: Replaces the learned parent, e.g. `heuristic_parent`.

        Returns:
            `success_rate` (coverage > 95%), `mean_steps_to_success` and
            `mean_final_cost` (pose cost to the goal at the end).
        """
        cfg, env = self.cfg, self.eval_env
        succ, steps, costs = [], [], []
        for i in range(episodes or cfg.eval_episodes):
            state, over, success = env.reset(seed=seed + i), False, False
            while not over:
                a_hi = (
                    parent_fn(state)
                    if parent_fn
                    else self._parent_action(state, explore=False, random_phase=False)
                )
                pose0 = torch.as_tensor(state[4:7])
                goal = F.subgoal_from_action(
                    pose0, F.GOAL, torch.as_tensor(a_hi, dtype=torch.float32)
                )
                for _ in range(cfg.c):
                    a_lo = self._child_step(state, goal.numpy(), 0.0)
                    target = F.child_target(
                        torch.as_tensor(state), torch.as_tensor(a_lo), cfg.act_power
                    ).numpy()
                    state, success, truncated = env.step(target)
                    if success or truncated:
                        over = True
                        break
            succ.append(success)
            steps.append(env.t)
            costs.append(F.pose_cost(torch.as_tensor(state[4:7]), F.GOAL).item())
        ok = np.asarray(succ)
        return {
            "success_rate": float(ok.mean()),
            "mean_steps_to_success": float(np.mean(np.asarray(steps)[ok])) if ok.any() else None,
            "mean_final_cost": float(np.mean(costs)),
        }

    def _evaluate_and_log(self, step: int, t0: float, final: bool = False) -> None:
        res = self.evaluate()
        rec = {"step": step, "time_s": round(time.time() - t0), **res, **self.stats, "final": final}
        rec["child_updates"] = self.child_updates
        self.log(
            f"step {step:>7} success={res['success_rate']:.2f} "
            f"final_cost={res['mean_final_cost']:.2f} "
            f"steps_to_success={res['mean_steps_to_success']} "
            f"hiro_changed={self.stats['hiro_changed']:.2f} ({rec['time_s']}s)"
        )
        with open(self.out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.save("last.pt")
        key = (res["success_rate"], -res["mean_final_cost"])
        if key > (self.best[0], -self.best[1]):
            self.best = (res["success_rate"], res["mean_final_cost"])
            self.save("best.pt")

    def save(self, name: str) -> None:
        """Writes `child`/`parent` blobs and the config to `out_dir/name`."""
        save_policy(
            self.out / name,
            child=self.child.state_dict(),
            parent=self.parent.state_dict(),
            config=asdict(self.cfg),
        )

    def close(self) -> None:
        """Releases both simulators."""
        self.env.close()
        self.eval_env.close()
