"""Oracle MPC worker: CEM over pusher actions inside a copy of the true simulator.

`CEMWorker` is the "no learned model can beat this" gate for the dynamics-model
track. At every re-plan it restores a private `Simulator` to the live env's
exact state, samples pusher action sequences, rolls them out under the real
physics, and keeps the sequence whose block poses end up closest to the
macro-command's subgoal. It is privileged (it reads the true physics state),
so it is an upper-bound baseline, not a deployable policy.

Action sequences are random walks of the pusher target: `a_t = clip(a_{t-1} +
delta_t)`, with `a_{-1}` the current pusher position. CEM refines the mean and
std of the deltas over a few iterations, and the previous plan (shifted) warm
starts the next one.

`ModelCEMWorker` runs the same planner but rolls the sequences out through a
learned dynamics ensemble (`dynamics.model`) instead of the simulator. It reads
only `info`, so unlike `CEMWorker` it needs no privileged access.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Worker
from cs5446_project.agents.greedy_planner import COST_PX, COST_RAD, T_COM
from cs5446_project.env import Pose
from cs5446_project.registry import register_worker
from cs5446_project.sim import SimState, Simulator

if TYPE_CHECKING:
    from cs5446_project.dynamics.model import DynamicsEnsemble

ARENA_LO, ARENA_HI = 25.0, 487.0  # keep pusher targets inside the walls


def _com(poses: np.ndarray) -> np.ndarray:
    """Centre of mass of the T for poses `(..., 3)`."""
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    off = np.stack([c * T_COM[0] - s * T_COM[1], s * T_COM[0] + c * T_COM[1]], axis=-1)
    return poses[..., :2] + off


def pose_costs(poses: np.ndarray, target: Pose) -> np.ndarray:
    """Distance to `target` for poses `(..., 3)`, in the planner's cost units.

    Same cost as `greedy_planner.pose_cost`: centre-of-mass distance / 30 px
    plus angle error / 20 degrees.
    """
    t = target.to_array()
    pos = np.linalg.norm(_com(poses) - _com(t), axis=-1)
    ang = np.abs((t[2] - poses[..., 2] + np.pi) % (2 * np.pi) - np.pi)
    return pos / COST_PX + ang / COST_RAD


class _CEMBase(Worker):
    """CEM planner over pusher action sequences; subclasses supply the rollout model.

    Args:
        action_space: The env's action space.
        horizon: Planning horizon in env steps.
        samples: Action sequences per CEM iteration.
        elites: Number of best sequences used to refit the sampling distribution.
        iters: CEM iterations per re-plan.
        replan_every: Env steps executed from one plan before re-planning.
        init_std: Initial std (pixels) of per-step pusher target deltas.
        max_delta: Largest per-step change of the pusher target (pixels).
        approach_weight: Weight of the shaping term that pulls the pusher toward
            the T while it is not touching it. 0 disables it.
        min_std: Floor (pixels) on the CEM std, which bounds fine-positioning precision.
        seed: Seed of the sampling RNG (overridden by `reset(seed)`).
    """

    def __init__(
        self,
        action_space: gym.Space,
        horizon: int = 10,
        samples: int = 64,
        elites: int = 6,
        iters: int = 3,
        replan_every: int = 2,
        init_std: float = 70.0,
        max_delta: float = 120.0,
        approach_weight: float = 0.05,
        min_std: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__(action_space)
        self.horizon, self.samples, self.elites = horizon, samples, elites
        self.iters, self.replan_every = iters, replan_every
        self.init_std, self.max_delta = init_std, max_delta
        self.approach_weight = approach_weight
        self.min_std = min_std
        self.rng = np.random.default_rng(seed)
        self._plan: np.ndarray | None = None  # (H, 2) pusher targets
        self._age = 0
        self._mean_delta = np.zeros((horizon, 2))

    @override
    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self._plan, self._age = None, 0
        self._mean_delta = np.zeros((self.horizon, 2))

    @override
    def start(self, command, subgoal: Pose, obs: Any, info: dict) -> None:
        self._plan, self._age = None, 0  # the objective changed: re-plan now

    @override
    def act(self, obs: Any, info: dict, command, subgoal: Pose) -> np.ndarray:
        if self._plan is None or self._age >= self.replan_every:
            self._plan = self._optimise(self._state(info), subgoal)
            self._age = 0
        action = self._plan[self._age]
        self._age += 1
        return np.clip(action, self.action_space.low, self.action_space.high).astype(
            self.action_space.dtype
        )

    def _sequences(self, base: np.ndarray, deltas: np.ndarray) -> np.ndarray:
        """Turns `(N, H, 2)` deltas into clipped random-walk targets from `base`."""
        deltas = np.clip(deltas, -self.max_delta, self.max_delta)
        return np.clip(base + np.cumsum(deltas, axis=1), ARENA_LO, ARENA_HI)

    def _state(self, info: dict) -> Any:
        """Planner start state, in whatever form `_rollout` consumes."""
        raise NotImplementedError

    def _rollout(self, state: Any, seqs: np.ndarray):
        """Simulates `(N, H, 2)` pusher target sequences from `state`.

        Returns:
            `(poses (N, H, 3), pusher (N, H, 2), contact (N, H) or None)`.
        """
        raise NotImplementedError

    def _costs(self, state: Any, seqs: np.ndarray, subgoal: Pose) -> np.ndarray:
        """Cost of each sequence: final + mean pose cost, plus approach shaping."""
        poses, pusher, contact = self._rollout(state, seqs)
        cost = pose_costs(poses, subgoal)
        total = cost[:, -1] + 0.5 * cost.mean(axis=1)
        if self.approach_weight > 0:
            gap = np.linalg.norm(pusher - _com(poses), axis=-1)
            far = np.clip(gap - 60.0, 0.0, None) / COST_PX
            if contact is not None:  # the true simulator reports pusher-T contact
                far = far * (contact == 0)
            total = total + self.approach_weight * far.mean(axis=1)
        return total

    @staticmethod
    def _agent_pos(state: Any) -> np.ndarray:
        raise NotImplementedError

    def _optimise(self, state: SimState, subgoal: Pose) -> np.ndarray:
        base = self._agent_pos(state)
        # Warm start: shift the previous mean forward by the steps already executed.
        shift = min(self.replan_every, self.horizon)
        mean = np.vstack([self._mean_delta[shift:], np.zeros((shift, 2))])
        std = np.full((self.horizon, 2), self.init_std)
        best_seq, best_cost = None, np.inf
        for _ in range(self.iters):
            deltas = mean + std * self.rng.standard_normal((self.samples, self.horizon, 2))
            deltas[0] = mean  # always evaluate the current mean
            seqs = self._sequences(base, deltas)
            costs = self._costs(state, seqs, subgoal)
            order = np.argsort(costs)
            elite = deltas[order[: self.elites]]
            mean, std = elite.mean(axis=0), np.maximum(elite.std(axis=0), self.min_std)
            if costs[order[0]] < best_cost:
                best_cost, best_seq = float(costs[order[0]]), seqs[order[0]]
        self._mean_delta = mean
        return best_seq


@register_worker("cem")
class CEMWorker(_CEMBase):
    """Executes a macro-command by CEM-planning in a copy of the real simulator.

    Privileged oracle: it reads the live env's exact physics state.

    Args:
        action_space: The env's action space.
        env: The live env, used only to copy its settings and read its exact
            state. Injected by `registry.build_agent`.
        **kwargs: Planner settings, see `_CEMBase`.
    """

    needs_env = True

    def __init__(self, action_space: gym.Space, env: gym.Env, **kwargs):
        super().__init__(action_space, **kwargs)
        self.env = env
        self.sim = Simulator(env)

    @override
    def _state(self, info: dict) -> SimState:
        return SimState.from_env(self.env)

    @staticmethod
    def _agent_pos(state: SimState) -> np.ndarray:
        return np.array(state.agent_pos)

    @override
    def _rollout(self, state: SimState, seqs: np.ndarray):
        rolls = [self.sim.rollout(state, s) for s in seqs]
        return (
            np.stack([r.block_poses for r in rolls]),
            np.stack([r.agent_pos for r in rolls]),
            np.stack([r.contact for r in rolls]),
        )


@register_worker("model-cem")
class ModelCEMWorker(_CEMBase):
    """Executes a macro-command by CEM-planning through a learned dynamics ensemble.

    Needs no simulator: the start state comes from `info` (`pos_agent`,
    `vel_agent`, `block_pose`) and all rollouts go through the model.

    Args:
        action_space: The env's action space.
        model: A `DynamicsEnsemble`, or the path of a checkpoint saved by
            `dynamics.model.save`.
        mode: Rollout mode of the ensemble: `"mean"` or `"ts"` (see
            `DynamicsEnsemble.step`).
        **kwargs: Planner settings, see `_CEMBase`.
    """

    def __init__(
        self,
        action_space: gym.Space,
        model: DynamicsEnsemble | str | Path,
        mode: str = "mean",
        **kwargs,
    ):
        import torch

        from cs5446_project.dynamics import model as dm

        super().__init__(action_space, **kwargs)
        self.model = dm.load(model) if isinstance(model, (str, Path)) else model.eval()
        self.mode = mode
        self._torch = torch

    @override
    def _state(self, info: dict) -> np.ndarray:
        return np.array(
            [*info["pos_agent"], *info["vel_agent"], *info["block_pose"]], dtype=np.float32
        )

    @staticmethod
    def _agent_pos(state: np.ndarray) -> np.ndarray:
        return state[:2].astype(float)

    @override
    def _rollout(self, state: np.ndarray, seqs: np.ndarray):
        torch = self._torch
        n, h = seqs.shape[:2]
        s = torch.as_tensor(state).expand(n, -1).contiguous()
        a = torch.as_tensor(seqs, dtype=torch.float32)
        out = []
        for t in range(h):
            s = self.model.step(s, a[:, t], mode=self.mode)
            out.append(s)
        traj = torch.stack(out, dim=1).numpy().astype(np.float64)
        return traj[..., 4:7], traj[..., 0:2], None
