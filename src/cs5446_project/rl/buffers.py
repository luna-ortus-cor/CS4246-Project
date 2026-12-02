"""Replay buffers for the child (per env step) and the parent (per decision).

Both store raw states and subgoals rather than features and rewards, so goals
can be relabeled at sampling time (HIRO's off-policy correction, HAC's hindsight
goals and actions) and rewards recomputed for the relabeled goal.
"""

from __future__ import annotations

import numpy as np
import torch

from cs5446_project.rl import features as F


class ChildBuffer:
    """Per-step child transitions `(state, action, next_state, subgoal)`.

    Each transition also stores a *hindsight pose*: where the T actually was
    at a random later step of the same subgoal window (HER "future" strategy),
    used as a replacement subgoal when sampling with `p_her > 0`.

    Args:
        capacity: Maximum number of transitions.
        seed: Seed for the hindsight-pose draw.
    """

    def __init__(self, capacity: int, seed: int = 0):
        self.cap = capacity
        self.s = np.zeros((capacity, 7), np.float32)
        self.a = np.zeros((capacity, 2), np.float32)
        self.sn = np.zeros((capacity, 7), np.float32)
        self.g = np.zeros((capacity, 3), np.float32)
        self.g_hind = np.zeros((capacity, 3), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.size, self.ptr = 0, 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add_window(
        self, states: np.ndarray, actions: np.ndarray, subgoal: np.ndarray, done: bool
    ) -> None:
        """Adds one subgoal window.

        Args:
            states: `(n + 1, 7)` states from the window start to its end.
            actions: `(n, 2)` normalised child actions.
            subgoal: `(3,)` absolute subgoal pose the child was pursuing.
            done: Whether the window ended in a terminal state (task success).
        """
        n = len(actions)
        poses = states[1:, 4:7]  # T pose after each step
        future = self.rng.integers(np.arange(n), n)  # a step t..n-1 of the window
        idx = (self.ptr + np.arange(n)) % self.cap
        self.s[idx], self.a[idx], self.sn[idx] = states[:-1], actions, states[1:]
        self.g[idx] = subgoal
        self.g_hind[idx] = poses[future]
        self.done[idx] = 0.0
        self.done[idx[-1]] = float(done)
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(
        self,
        batch: int,
        p_her: float = 0.0,
        reach_bonus: float = 0.0,
        tiers: tuple[tuple[float, float], ...] = ((5.0, 3.0),),
        dense: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Samples a batch with rewards `-pose_cost(next T pose, subgoal)`.

        Args:
            batch: Batch size.
            p_her: Probability of replacing a transition's subgoal with its
                hindsight pose (hindsight goal transitions).
            reach_bonus: Extra reward per tolerance tier met by the next T pose
                relative to the (possibly relabeled) subgoal, which sharpens fine
                positioning.
            tiers: `(pixels, degrees)` tolerances, each worth `reach_bonus`. Finishing
                the task needs about 2 px / 1.5 deg (95% coverage), so a tier at
                the 5 px / 3 deg done tolerance alone stops rewarding too early.
            dense: Weight of a progress term `pose_cost(before) - pose_cost(after)`
                (to the possibly relabeled subgoal) added to the reward. `-cost` is
                nearly flat in the last pixels; progress is not.

        Returns:
            Tensors `s, a, sn, g, rew, done`.
        """
        i = self.rng.integers(0, self.size, batch)
        g = self.g[i].copy()
        if p_her > 0:
            swap = self.rng.random(batch) < p_her
            g[swap] = self.g_hind[i][swap]
        s, a, sn, g = (torch.as_tensor(x) for x in (self.s[i], self.a[i], self.sn[i], g))
        rew = -F.pose_cost(F.block_pose(sn), g)
        if dense:
            rew = rew + dense * (F.pose_cost(F.block_pose(s), g) - F.pose_cost(F.block_pose(sn), g))
        if reach_bonus:
            for px, deg in tiers:
                rew = rew + reach_bonus * F.reached(F.block_pose(sn), g, px, deg).float()
        return {"s": s, "a": a, "sn": sn, "g": g, "rew": rew, "done": torch.as_tensor(self.done[i])}


class ParentBuffer:
    """Per-decision parent transitions with the child's low-level trajectory.

    Args:
        capacity: Maximum number of transitions.
        c: Window length (child steps per decision).
        seed: Sampling seed.
    """

    def __init__(self, capacity: int, c: int, seed: int = 0):
        self.cap, self.c = capacity, c
        self.s0 = np.zeros((capacity, 7), np.float32)
        self.a = np.zeros((capacity, 3), np.float32)
        self.rew = np.zeros(capacity, np.float32)
        self.sc = np.zeros((capacity, 7), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.seq_s = np.zeros((capacity, c + 1, 7), np.float32)
        self.seq_a = np.zeros((capacity, c, 2), np.float32)
        self.n = np.zeros(capacity, np.int32)
        self.size, self.ptr = 0, 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        parent_action: np.ndarray,
        reward: float,
        done: bool,
    ) -> None:
        """Adds one parent transition.

        Args:
            states: `(n + 1, 7)` child-level states of the window (`n <= c`).
            actions: `(n, 2)` child actions executed in it.
            parent_action: `(3,)` parent action (possibly relabeled).
            reward: Parent reward for the window.
            done: Terminal flag (task success, or a failed subgoal test).
        """
        n, k = len(actions), self.ptr
        self.s0[k], self.sc[k] = states[0], states[-1]
        self.a[k], self.rew[k], self.done[k], self.n[k] = parent_action, reward, float(done), n
        self.seq_s[k, : n + 1], self.seq_a[k, :n] = states, actions
        self.ptr = (k + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch: int) -> dict[str, torch.Tensor]:
        """Samples a batch of parent transitions (tensors, including trajectories)."""
        i = self.rng.integers(0, self.size, batch)
        t = torch.as_tensor
        mask = (np.arange(self.c)[None] < self.n[i][:, None]).astype(np.float32)
        return {
            "s0": t(self.s0[i]), "a": t(self.a[i]), "rew": t(self.rew[i]), "sc": t(self.sc[i]),
            "done": t(self.done[i]), "seq_s": t(self.seq_s[i]), "seq_a": t(self.seq_a[i]),
            "mask": t(mask),
        }  # fmt: skip
