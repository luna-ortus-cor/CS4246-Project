"""Child (worker) tooling: scripted-demonstrator data, behaviour cloning and evaluation.

The child maps `child_features(state, subgoal)` to a pusher displacement in the
T's frame. It is warm-started by cloning `agents.scripted.PushController`
pursuing random subgoals, then refined by TD3 inside `hrl.HRLTrainer`.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch

from cs5446_project.agents.scripted import PushController
from cs5446_project.commands import MacroCommand
from cs5446_project.env import Pose
from cs5446_project.rl import features as F
from cs5446_project.rl.env import TrainEnv
from cs5446_project.rl.td3 import Actor

# Command-box subgoal actions (the 26 macro-commands as parent actions in [-1, 1]^3).
_COMMAND_ACTIONS = np.array(
    [c.delta / F.SUBGOAL_SCALE.numpy() for c in list(MacroCommand)[:26]], dtype=np.float32
)


def random_parent_action(
    rng: np.random.Generator, p_command: float = 0.35, p_small: float = 0.3
) -> np.ndarray:
    """A random subgoal action for child training and evaluation.

    A macro-command's action with probability `p_command`; a small uniform
    action (a tenth of the box, i.e. a few pixels and degrees: the fine positioning
    needed to finish the task) with probability `p_small`; otherwise uniform in
    the whole action box.
    """
    u = rng.random()
    if u < p_command:
        return _COMMAND_ACTIONS[rng.integers(len(_COMMAND_ACTIONS))].copy()
    if u < p_command + p_small:
        return rng.uniform(-0.15, 0.15, size=3).astype(np.float32)
    return rng.uniform(-1.0, 1.0, size=3).astype(np.float32)


def _subgoal(state: np.ndarray, a_hi: np.ndarray) -> np.ndarray:
    pose = torch.as_tensor(state[4:7])
    return F.subgoal_from_action(pose, F.GOAL, torch.as_tensor(a_hi)).numpy()


def collect_bc_data(
    n_steps: int, c: int = 20, seed: int = 0, noise_px: float = 10.0, dart_prob: float = 0.3
) -> dict[str, np.ndarray]:
    """Rolls out the scripted controller on random subgoal windows.

    The controller pursues each subgoal for `c` steps. With probability `dart_prob`
    per window the executed action gets Gaussian noise (DART-style), so the
    data covers states slightly off the demonstrator's path; the label is
    always the controller's own action.

    Args:
        n_steps: Number of (state, subgoal, action) samples.
        c: Window length.
        seed: Seed for starts, subgoals and noise.
        noise_px: Std of the executed-action noise in pixels.
        dart_prob: Fraction of windows executed with noise.

    Returns:
        Arrays `state (N, 7)`, `subgoal (N, 3)`, `action (N, 2)` (normalised).
    """
    rng = np.random.default_rng(seed)
    env = TrainEnv()
    controller = PushController()
    states, goals, actions = [], [], []
    ep = 0
    state = env.reset(seed=seed)
    while len(states) < n_steps:
        a_hi = random_parent_action(rng)
        goal = _subgoal(state, a_hi)
        controller.reset()
        noisy = rng.random() < dart_prob
        over = False
        for _ in range(c):
            info = {"block_pose": state[4:7], "pos_agent": state[0:2]}
            target = controller.act(info, Pose.from_array(goal))
            label = F.action_from_target(torch.as_tensor(state), torch.as_tensor(target)).numpy()
            states.append(state)
            goals.append(goal)
            actions.append(label)
            exec_target = target + (rng.normal(0, noise_px, 2) if noisy else 0.0)
            state, success, truncated = env.step(exec_target)
            if success or truncated:
                over = True
                break
        if over:
            ep += 1
            state = env.reset(
                seed=seed + ep
            )  # consecutive seeds stay inside the benchmark's train split
    env.close()
    return {
        "state": np.asarray(states, np.float32),
        "subgoal": np.asarray(goals, np.float32),
        "action": np.asarray(actions, np.float32),
    }


def train_bc(
    actor: Actor,
    data: dict[str, np.ndarray],
    epochs: int = 20,
    batch: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    power: float = 1.0,
    log: Callable[[str], None] = print,
) -> float:
    """Fits `actor` to the scripted actions by MSE on the tanh output.

    Args:
        power: Action curve exponent of the child being trained (see
            `features.child_target`); the stored labels assume 1 and are converted.

    Returns:
        Final training MSE.
    """
    torch.manual_seed(seed)
    dev = next(actor.parameters()).device
    x = F.child_features(torch.as_tensor(data["state"]), torch.as_tensor(data["subgoal"])).to(dev)
    y = F._curve(torch.as_tensor(data["action"]), 1.0 / power).to(dev)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(x) // batch), lr * 0.05)
    mse, t0 = float("nan"), time.time()
    for epoch in range(epochs):
        perm = torch.randperm(len(x))
        total, n = 0.0, 0
        for k in range(len(x) // batch):
            idx = perm[k * batch : (k + 1) * batch].to(dev)
            loss = torch.nn.functional.mse_loss(actor(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
        mse = total / max(n, 1)
        log(f"bc epoch {epoch + 1}/{epochs} mse={mse:.4f} ({time.time() - t0:.0f}s)")
    return mse


def evaluate_child(
    policy: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    n_windows: int = 200,
    c: int = 20,
    seed: int = 10_000,
) -> dict[str, float]:
    """How well a child reaches subgoals in `c` steps, with random subgoals.

    Starts from random states and picks subgoals the way `collect_bc_data`
    does; runs the child for `c` steps without noise.

    Args:
        policy: `policy(state7, subgoal, t) -> pusher target [x, y]` where `t` is
            the step within the window (0 on the first step: reset stateful
            controllers there).
        n_windows: Number of windows.
        c: Window length.
        seed: Seed (disjoint from training seeds).

    Returns:
        `remaining` (mean of end cost / start cost, lower is better),
        `reached` (fraction ending within 0.3 of start cost... see below) and
        `mean_end_cost`.
    """
    rng = np.random.default_rng(seed)
    env = TrainEnv()
    ratios, ends = [], []
    for w in range(n_windows):
        state = env.reset(seed=seed + w)
        # Move the pusher randomly first so the start is not always "pusher far away".
        a_hi = random_parent_action(rng)
        goal = _subgoal(state, a_hi)
        start = F.pose_cost(torch.as_tensor(state[4:7]), torch.as_tensor(goal)).item()
        for t in range(c):
            state, success, truncated = env.step(policy(state, goal, t))
            if success or truncated:
                break
        end = F.pose_cost(torch.as_tensor(state[4:7]), torch.as_tensor(goal)).item()
        if start > 0.2:  # skip near-zero subgoals (ratio is meaningless)
            ratios.append(end / start)
        ends.append(end)
    env.close()
    return {
        "remaining": float(np.mean(ratios)),
        "frac_halved": float(np.mean(np.asarray(ratios) < 0.5)),
        "mean_end_cost": float(np.mean(ends)),
    }


def evaluate_precision(
    policy: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    n_windows: int = 200,
    c: int = 20,
    seed: int = 20_000,
    max_px: float = 10.0,
    max_deg: float = 5.0,
) -> dict[str, float]:
    """Fine-positioning benchmark: tiny subgoals, judged by the done tolerance.

    Each window asks for a random displacement of up to `max_px` per axis and
    `max_deg` of rotation (the size of the last corrections before success) from a
    random start, runs the child for `c` steps without noise, and checks whether
    the T ends within 5 px and 3 degrees (`commands.DONE_TIGHT`) of the subgoal.

    Args:
        policy: As in `evaluate_child`.
        n_windows: Number of windows.
        c: Window length.
        seed: Seed (disjoint from training and `evaluate_child`).
        max_px: Largest subgoal offset per axis in pixels.
        max_deg: Largest subgoal rotation in degrees.

    Returns:
        `within_tol` (fraction ending within 5 px / 3 deg), `within_success_tol` (within
        2 px / 1.5 deg, about what 95% coverage needs), `mean_pos_err` (px),
        `median_pos_err` (px), `mean_ang_err_deg` and `frac_worse` (windows that
        end farther from the subgoal than they started).
    """
    rng = np.random.default_rng(seed)
    env = TrainEnv()
    pos_end, ang_end, worse, within, tight = [], [], [], [], []
    for w in range(n_windows):
        state = env.reset(seed=seed + w)
        pose = state[4:7].copy()
        goal = pose + np.array(
            [*rng.uniform(-max_px, max_px, 2), np.deg2rad(rng.uniform(-max_deg, max_deg))],
            dtype=np.float32,
        )
        start_cost = F.pose_cost(torch.as_tensor(pose), torch.as_tensor(goal)).item()
        for t in range(c):
            state, success, truncated = env.step(policy(state, goal, t))
            if success or truncated:
                break
        end = torch.as_tensor(state[4:7])
        g = torch.as_tensor(goal)
        pos_end.append(float(np.linalg.norm(state[4:6] - goal[:2])))
        ang_end.append(abs(float(F.wrap(g[2] - end[2]))))
        within.append(bool(F.reached(end, g)))
        tight.append(bool(F.reached(end, g, 2.0, 1.5)))
        worse.append(F.pose_cost(end, g).item() > start_cost)
    env.close()
    return {
        "within_tol": float(np.mean(within)),
        "within_success_tol": float(np.mean(tight)),
        "mean_pos_err": float(np.mean(pos_end)),
        "median_pos_err": float(np.median(pos_end)),
        "mean_ang_err_deg": float(np.rad2deg(np.mean(ang_end))),
        "frac_worse": float(np.mean(worse)),
    }


def actor_policy(
    actor: Actor, power: float = 1.0
) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    """Wraps a child actor as a deterministic `evaluate_child` policy."""

    dev = next(actor.parameters()).device

    def policy(state: np.ndarray, goal: np.ndarray, t: int) -> np.ndarray:
        s, g = torch.as_tensor(state), torch.as_tensor(goal)
        with torch.no_grad():
            a = actor(F.child_features(s, g).to(dev)).cpu()
        return F.child_target(s, a, power).numpy()

    return policy


def scripted_policy() -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    """The scripted controller as an `evaluate_child` policy (the child's teacher)."""
    controller = PushController()

    def policy(state: np.ndarray, goal: np.ndarray, t: int) -> np.ndarray:
        if t == 0:
            controller.reset()
        info = {"block_pose": state[4:7], "pos_agent": state[0:2]}
        return controller.act(info, Pose.from_array(goal))

    return policy
