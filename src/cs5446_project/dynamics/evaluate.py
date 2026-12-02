"""Multi-step prediction error of a dynamics model, split by contact.

Windows of `H` consecutive transitions are cut from held-out episodes. The model is
rolled out open loop from the true start state under the true actions, and its
T pose and pusher position are compared with the true ones. Windows are
classified by contact in the true trajectory:

- `free`: no pusher-T contact in the window.
- `onset`: no contact on the first step, contact later (the contact event the
  model must anticipate).
- `sustained`: contact already on the first step.

Reference predictors give scale to the numbers:

- `static`: the T never moves.
- `sim_v0`: the true simulator restarted with the T's velocity zeroed. This is
  the best any model that does not observe the T's velocity could do (it
  isolates partial observability from model error).
"""

from __future__ import annotations

import numpy as np
import torch

from cs5446_project.dynamics import model as dm
from cs5446_project.sim import SimState, Simulator

CLASSES = ("free", "onset", "sustained")


def windows(data: dict[str, np.ndarray], horizon: int, stride: int = 3) -> np.ndarray:
    """Start indices of all length-`horizon` windows inside one episode.

    Args:
        data: Dataset from `data.collect` (episodes stored contiguously).
        horizon: Window length in steps.
        stride: Spacing between window starts.

    Returns:
        Array of start row indices.
    """
    ep = data["episode"]
    starts = np.arange(0, len(ep) - horizon, stride)
    ok = ep[starts] == ep[starts + horizon - 1]
    return starts[ok]


def classify(contact: np.ndarray) -> int:
    """Class index (into `CLASSES`) of a window's per-step contact counts."""
    if not contact.any():
        return 0
    return 2 if contact[0] > 0 else 1


def _angle_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


@torch.no_grad()
def rollout_model(
    model: dm.DynamicsEnsemble, state0: np.ndarray, actions: np.ndarray, mode: str = "mean"
) -> np.ndarray:
    """Open-loop model rollouts.

    Args:
        model: Trained ensemble.
        state0: `(B, >=7)` start states.
        actions: `(B, H, 2)` action sequences.
        mode: `"mean"` or `"ts"` (see `DynamicsEnsemble.step`).

    Returns:
        `(B, H, 7)` predicted model states after each action.
    """
    s = torch.as_tensor(state0[:, :7], dtype=torch.float32)
    a = torch.as_tensor(actions, dtype=torch.float32)
    out = []
    for t in range(a.shape[1]):
        s = model.step(s, a[:, t], mode=mode)
        out.append(s)
    return torch.stack(out, dim=1).numpy()


def rollout_sim(sim: Simulator, state0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Reference rollouts in the true simulator with the T's velocity zeroed.

    Args:
        sim: Simulator to use.
        state0: `(B, STATE_DIM)` start states.
        actions: `(B, H, 2)` action sequences.

    Returns:
        `(B, H, 7)` states `[agent xy, agent vel(0), block xy, theta]`; entries 2:4
        are filled with zeros (only poses are compared).
    """
    out = np.zeros((len(state0), actions.shape[1], 7))
    for i, (s, a) in enumerate(zip(state0, actions)):
        s = s.copy()
        s[7:10] = 0.0  # unobserved T velocity
        r = sim.rollout(SimState.from_array(s), a)
        out[i, :, 0:2] = r.agent_pos
        out[i, :, 4:7] = r.block_poses
    return out


def evaluate(
    model: dm.DynamicsEnsemble,
    data: dict[str, np.ndarray],
    horizons: tuple[int, ...] = (1, 2, 5, 10, 20),
    max_windows: int = 1500,
    seed: int = 0,
    mode: str = "mean",
    sim: Simulator | None = None,
) -> dict:
    """Multi-step error of `model` per horizon and contact class.

    Args:
        model: Trained ensemble.
        data: Held-out dataset (never used for training or model selection).
        horizons: Window lengths in env steps.
        max_windows: Windows sampled per horizon.
        seed: Seed for the window subsample.
        mode: Rollout mode for the model (`"mean"` or `"ts"`).
        sim: Simulator for the `sim_v0` reference; skipped if None.

    Returns:
        `{horizon: {class: {n, <predictor>: {pos_mean, pos_med, pos_p90,
        ang_mean_deg, ang_med_deg, pusher_mean}}}}` for predictors `model`,
        `static` and (if `sim`) `sim_v0`.
    """
    rng = np.random.default_rng(seed)
    result: dict = {}
    for h in horizons:
        idx = windows(data, h)
        if len(idx) > max_windows:
            idx = rng.choice(idx, max_windows, replace=False)
        rows = idx[:, None] + np.arange(h)[None]
        s0 = data["state"][idx]
        acts = data["action"][rows]
        true = data["next_state"][rows]  # (B, H, STATE_DIM)
        cls = np.array([classify(data["contact"][r]) for r in rows])
        preds = {"model": rollout_model(model, s0, acts, mode)}
        preds["static"] = np.repeat(s0[:, None, :7], h, axis=1)
        if sim is not None:
            preds["sim_v0"] = rollout_sim(sim, s0, acts)
        result[h] = {}
        for ci, name in enumerate(CLASSES):
            sel = cls == ci
            entry = {"n": int(sel.sum())}
            if sel.any():
                for pname, p in preds.items():
                    pos = np.linalg.norm(p[sel, -1, 4:6] - true[sel, -1, 4:6], axis=-1)
                    ang = np.rad2deg(_angle_err(p[sel, -1, 6], true[sel, -1, 6]))
                    pusher = np.linalg.norm(p[sel, -1, 0:2] - true[sel, -1, 0:2], axis=-1)
                    entry[pname] = {
                        "pos_mean": float(pos.mean()),
                        "pos_med": float(np.median(pos)),
                        "pos_p90": float(np.quantile(pos, 0.9)),
                        "ang_mean_deg": float(ang.mean()),
                        "ang_med_deg": float(np.median(ang)),
                        "pusher_mean": float(pusher.mean()),
                    }
            result[h][name] = entry
    return result


@torch.no_grad()
def one_step_disagreement(
    model: dm.DynamicsEnsemble, data: dict[str, np.ndarray], n: int = 20000, seed: int = 0
) -> dict:
    """Mean ensemble disagreement on the T displacement, by contact on the step."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data["state"]), min(n, len(data["state"])), replace=False)
    s = torch.as_tensor(data["state"][idx])
    a = torch.as_tensor(data["action"][idx])
    pred, std = model.predict_targets(s, a)
    if pred.shape[0] > 1:
        spread = pred[..., 4:6].std(0).norm(dim=-1).numpy()  # across members, px
    else:  # single-model (jump SDE): its own predictive std instead of member spread
        spread = std[0, :, 4:6].norm(dim=-1).numpy()
    contact = data["contact"][idx] > 0
    return {
        "contact": float(spread[contact].mean()),
        "no_contact": float(spread[~contact].mean()),
        "n_contact": int(contact.sum()),
    }


def format_table(result: dict) -> str:
    """Renders `evaluate` output as a text table (block position error in px)."""
    lines = [
        f"{'H':>3} {'class':<10} {'n':>5} | {'model mean/med/p90':>22} | "
        f"{'sim_v0 mean':>11} {'static mean':>11} | {'ang model/static (deg)':>22}"
    ]
    for h, classes in result.items():
        for name in CLASSES:
            e = classes[name]
            if e["n"] == 0:
                continue
            m, st = e["model"], e["static"]
            sv = e.get("sim_v0", {}).get("pos_mean", float("nan"))
            lines.append(
                f"{h:>3} {name:<10} {e['n']:>5} | "
                f"{m['pos_mean']:>7.2f}/{m['pos_med']:>6.2f}/{m['pos_p90']:>6.2f} | "
                f"{sv:>11.2f} {st['pos_mean']:>11.2f} | "
                f"{m['ang_mean_deg']:>10.2f} /{st['ang_mean_deg']:>9.2f}"
            )
    return "\n".join(lines)
