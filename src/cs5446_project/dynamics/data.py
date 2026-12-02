"""Collects (state, action, next state, contact) transitions from the true simulator.

Behaviour policies are mixed so the data contains plenty of pusher-T contact
(the hard part to model) as well as free pusher motion:

- `scripted_goal`: `PushController` pushes the T to the goal.
- `scripted_random`: `PushController` pushes the T to random target poses.
- `scripted_noisy`: the above plus Gaussian action noise (broader contact outcomes).
- `jab`: pusher targets scattered around the T (random contacts).
- `random`: uniform pusher targets held for a few steps (mostly no contact).

Attributes:
    SOURCES: Behaviour names, in the order of their ids in the saved data.
    DEFAULT_MIX: Probability of each source per episode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cs5446_project.agents.scripted import PushController
from cs5446_project.commands import GOAL_POSE
from cs5446_project.env import Pose, make_env
from cs5446_project.sim import STATE_DIM, SimState, Simulator

SOURCES = ("scripted_goal", "scripted_random", "scripted_noisy", "jab", "random")
DEFAULT_MIX = (0.25, 0.25, 0.20, 0.20, 0.10)


class _Behaviour:
    """One episode's action source."""

    def __init__(self, source: str, rng: np.random.Generator):
        self.source, self.rng = source, rng
        self.controller = PushController()
        self.target = GOAL_POSE
        self.hold, self.held = 0, np.zeros(2)
        self._new_target()

    def _new_target(self) -> None:
        if self.source in ("scripted_random", "scripted_noisy"):
            xy = self.rng.uniform(120, 392, size=2)
            self.target = Pose(xy[0], xy[1], float(self.rng.uniform(-np.pi, np.pi)))
        self.controller.reset()

    def act(self, state: SimState, t: int) -> np.ndarray:
        info = state.info()
        if self.source in ("scripted_random", "scripted_noisy") and t % 40 == 0 and t > 0:
            self._new_target()
        if self.source in ("scripted_goal", "scripted_random", "scripted_noisy"):
            action = self.controller.act(info, self.target)
            if self.source == "scripted_noisy":
                action = action + self.rng.normal(0.0, 20.0, size=2)
        elif self.source == "jab":
            action = np.array(state.block_pos) + self.rng.normal(0.0, 60.0, size=2)
        else:
            if self.hold == 0:
                self.held = self.rng.uniform(10.0, 502.0, size=2)
                self.hold = int(self.rng.integers(1, 9))
            self.hold -= 1
            action = self.held
        return np.clip(action, 0.0, 512.0)


def collect(
    n_steps: int,
    seed: int = 0,
    mix: tuple[float, ...] = DEFAULT_MIX,
    max_episode_steps: int = 150,
) -> dict[str, np.ndarray]:
    """Collects about `n_steps` transitions from the true simulator.

    Args:
        n_steps: Target number of transitions (the last episode may overshoot).
        seed: Seed of the first episode; episode `i` uses `seed + i`.
        mix: Probability of each behaviour in `SOURCES`.
        max_episode_steps: Episode length cap.

    Returns:
        Dict of arrays: `state` / `next_state` `(N, STATE_DIM)`, `action`
        `(N, 2)`, `contact` `(N,)` pusher-T contact substeps, `episode` `(N,)`,
        `t` `(N,)` step index within the episode, `source` `(N,)` index into
        `SOURCES`.
    """
    env = make_env(render_mode=None)
    sim = Simulator(env)
    states, actions, nexts, contacts, episodes, steps, sources = ([] for _ in range(7))
    total, ep = 0, 0
    while total < n_steps:
        rng = np.random.default_rng(seed + ep)
        source = int(rng.choice(len(SOURCES), p=np.asarray(mix) / np.sum(mix)))
        behaviour = _Behaviour(SOURCES[source], rng)
        state = sim.reset(seed=seed + ep)
        length = int(rng.integers(max_episode_steps // 2, max_episode_steps + 1))
        for t in range(length):
            action = behaviour.act(state, t)
            contact = sim.step(action)
            nxt = sim.snapshot()
            states.append(state.to_array())
            actions.append(action)
            nexts.append(nxt.to_array())
            contacts.append(contact)
            episodes.append(ep)
            steps.append(t)
            sources.append(source)
            state = nxt
        total += length
        ep += 1
    sim.close()
    env.close()
    return {
        "state": np.asarray(states, dtype=np.float32).reshape(-1, STATE_DIM),
        "action": np.asarray(actions, dtype=np.float32),
        "next_state": np.asarray(nexts, dtype=np.float32).reshape(-1, STATE_DIM),
        "contact": np.asarray(contacts, dtype=np.int16),
        "episode": np.asarray(episodes, dtype=np.int32) + seed,
        "t": np.asarray(steps, dtype=np.int16),
        "source": np.asarray(sources, dtype=np.int8),
    }


def save(path: str | Path, data: dict[str, np.ndarray]) -> None:
    """Writes a dataset from `collect` to a compressed `.npz`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load(path: str | Path) -> dict[str, np.ndarray]:
    """Reads a dataset written by `save`."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
