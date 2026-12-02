"""Training callbacks shared by the PPO training scripts."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

RESUME_FILE = "resume.json"


class CommandStatsCallback(BaseCallback):
    """Tracks the worker's training success per kind of command.

    Logs `rollout/success_<kind>` and `rollout/no_touch_<kind>` (the fraction
    of commands that ended without the pusher touching the T, the sign of a
    worker that learned to avoid it) for kinds "translate", "rotate" and
    "both", over the last `window` commands of each kind, once per rollout.

    Args:
        window: Commands remembered per kind.
    """

    def __init__(self, window: int = 200):
        super().__init__()
        self.records: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done and "kind" in info:
                self.records[info["kind"]].append((info["is_success"], info["touched"]))
        return True

    def _on_rollout_end(self) -> None:
        for kind, rows in sorted(self.records.items()):
            rows = np.asarray(rows, dtype=np.float64)
            self.logger.record(f"rollout/success_{kind}", float(rows[:, 0].mean()))
            self.logger.record(f"rollout/no_touch_{kind}", float(1.0 - rows[:, 1].mean()))


class MinStdCallback(BaseCallback):
    """Keeps the policy's action noise at or above `min_std` after every update.

    With no entropy bonus PPO shrank the noise to ~0.035 of the action range,
    too little to find new ways of pushing. Only for a plain Gaussian policy
    (not gSDE, whose `log_std` means something else).

    Args:
        min_std: Smallest allowed std, as a fraction of the `[-1, 1]` action range.
    """

    def __init__(self, min_std: float):
        super().__init__()
        self.min_log_std = float(np.log(min_std))

    def _on_rollout_start(self) -> None:
        # Runs before each rollout, i.e. right after the previous update.
        self.model.policy.log_std.data.clamp_(min=self.min_log_std)

    def _on_step(self) -> bool:
        return True


class SuccessEvalCallback(EvalCallback):
    """`EvalCallback` that keeps the model with the best eval success rate.

    SB3's own best-model selection uses mean episode reward, which mixes the
    shaping terms in; success is the measure that matters. Ties (e.g. two
    evals at 100%) go to the higher mean reward. A small periodic eval is a
    noisy selector, so the training scripts evaluate `final_model.zip`; the
    eval curve in `progress.csv` is for monitoring.

    Args:
        *args: Passed to `EvalCallback` (eval env first).
        best_path: Where to save the best model (`.zip`).
        **kwargs: Passed to `EvalCallback`; `best_model_save_path` is not
            allowed, since this callback does its own saving.
    """

    def __init__(self, *args, best_path: Path, **kwargs):
        if "best_model_save_path" in kwargs:
            raise TypeError("SuccessEvalCallback saves to best_path instead")
        super().__init__(*args, **kwargs)
        self.best_path = Path(best_path)
        self.best_score = (-np.inf, -np.inf)

    def _on_step(self) -> bool:
        evaluated = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        keep_going = super()._on_step()
        if evaluated:
            success = float(np.mean(self._is_success_buffer)) if self._is_success_buffer else 0.0
            score = (success, float(self.last_mean_reward))
            if score > self.best_score:
                self.best_score = score
                self.model.save(self.best_path)
                if self.verbose:
                    print(f"New best eval success rate: {success:.2f}")
        return keep_going


class EpisodeInfoCallback(BaseCallback):
    """Logs the mean of chosen `info` values at the end of each episode.

    Records `rollout/<key>` over the last `window` episodes, once per rollout.

    Args:
        keys: Info keys to average (their values at the episode's last step).
        window: Episodes remembered.
    """

    def __init__(self, keys: tuple[str, ...], window: int = 100):
        super().__init__()
        self.keys = keys
        self.values = {key: deque(maxlen=window) for key in keys}

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                for key in self.keys:
                    if key in info:
                        self.values[key].append(float(info[key]))
        return True

    def _on_rollout_end(self) -> None:
        for key, values in self.values.items():
            if values:
                self.logger.record(f"rollout/{key}", float(np.mean(values)))


class InfoSumCallback(BaseCallback):
    """Logs the running total of a per-step `info` value.

    For the planner, whose steps are decisions, summing `command_steps` gives
    the env steps simulated so far (`time/env_steps`), so its budget can be
    compared with agents whose steps are env steps.

    Args:
        key: Info key to sum.
        name: Logger key to record the total under.
        stop_at: Stop training once the total reaches this; None never stops.
    """

    def __init__(
        self, key: str = "command_steps", name: str = "time/env_steps", stop_at: int | None = None
    ):
        super().__init__()
        self.key = key
        self.name = name
        self.stop_at = stop_at
        self.total = 0

    def _on_step(self) -> bool:
        self.total += sum(int(info.get(self.key, 0)) for info in self.locals["infos"])
        return self.stop_at is None or self.total < self.stop_at

    def _on_rollout_end(self) -> None:
        self.logger.record(self.name, self.total)

    def _on_training_end(self) -> None:
        self.logger.record(self.name, self.total)


class ResumeCheckpointCallback(BaseCallback):
    """Checkpoints at rollout boundaries, so a run can resume exactly where it stopped.

    PPO changes its weights only between rollouts, so the state at the start
    of a rollout (weights, optimizer, step count, `extra()`) is a clean resume
    point. It is kept in memory at every rollout start and written to
    `ckpt_<N>_steps.zip` plus `resume.json` every `save_every` steps and by
    `save()` (e.g. on an interruption); the half-collected rollout is then
    simply collected again. `resume.json` is written after the model, and
    atomically, so it always points at a complete file.

    Args:
        out: The phase's run directory.
        save_every: PPO timesteps (env steps, or decisions for a planner)
            between saved checkpoints.
        wall_before: Wall time (seconds) of earlier attempts at this phase.
        extra: Returns more state to store (e.g. the planner's env-step total).
    """

    def __init__(
        self,
        out: Path,
        save_every: int,
        wall_before: float = 0.0,
        extra: Callable[[], dict] | None = None,
    ):
        super().__init__()
        self.out = Path(out)
        self.save_every = save_every
        self.wall_before = wall_before
        self.extra = extra or dict
        self._t0: float | None = None
        self._boundary: dict | None = None
        self._last_saved = 0

    def _on_training_start(self) -> None:
        self._t0 = time.perf_counter()
        self._last_saved = self.model.num_timesteps

    def _on_rollout_start(self) -> None:
        import copy

        policy = self.model.policy
        self._boundary = {
            "num_timesteps": int(self.model.num_timesteps),
            "policy": copy.deepcopy(policy.state_dict()),
            "optimizer": copy.deepcopy(policy.optimizer.state_dict()),
            "extra": self.extra(),
        }
        if self.model.num_timesteps - self._last_saved >= self.save_every:
            self.save()

    def _on_step(self) -> bool:
        return True

    @property
    def started(self) -> bool:
        """Whether a rollout has started, i.e. there is a resume point to save."""
        return self._boundary is not None

    def wall(self) -> float:
        """Training wall time (seconds) over all attempts at this phase."""
        return self.wall_before + (0.0 if self._t0 is None else time.perf_counter() - self._t0)

    def save(self) -> None:
        """Saves the latest rollout-start state and points `resume.json` at it."""
        b, model = self._boundary, self.model
        model.policy.load_state_dict(b["policy"])
        model.policy.optimizer.load_state_dict(b["optimizer"])
        model.num_timesteps = b["num_timesteps"]
        name = f"ckpt_{b['num_timesteps']}_steps.zip"
        model.save(self.out / name)
        state = {
            "model": name,
            "num_timesteps": b["num_timesteps"],
            "wall_s": self.wall(),
            **b["extra"],
        }
        tmp = self.out / f"{RESUME_FILE}.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, self.out / RESUME_FILE)
        self._last_saved = b["num_timesteps"]
