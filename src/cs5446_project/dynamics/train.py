"""Trains the dynamics ensemble on collected transitions."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from cs5446_project.dynamics import model as dm
from cs5446_project.rl.td3 import resolve_device


def _tensors(data: dict[str, np.ndarray], geometry: bool = False):
    state = torch.as_tensor(data["state"])
    action = torch.as_tensor(data["action"])
    nxt = torch.as_tensor(data["next_state"])
    return state, action, dm.featurize(state, action, geometry), dm.targets_from(state, nxt)


def train(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    out: str | Path,
    members: int = 5,
    hidden: int = 256,
    layers: int = 3,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    loss_type: str = "mse+var",
    geometry: bool = False,
    device: str = "cpu",
    log=print,
) -> dm.DynamicsEnsemble:
    """Fits a `DynamicsEnsemble` by Gaussian NLL with per-member random batches.

    Each member draws its own minibatches (sampling with replacement), which
    acts as a bootstrap and decorrelates the members.

    Args:
        train_data: Dataset from `data.collect` used for fitting.
        val_data: Held-out dataset used for model selection (best epoch kept).
        out: Where to save the best checkpoint.
        members: Ensemble size.
        hidden: Hidden width.
        layers: Number of hidden layers.
        epochs: Passes over the training set.
        batch_size: Minibatch size per member.
        lr: Adam learning rate (cosine-decayed to 1% of it).
        seed: Seed for initialisation and batch sampling.
        loss_type: `"mse+var"` or `"nll"` (see `DynamicsEnsemble.loss`).
        geometry: Use the T-geometry input features.
        device: `"cpu"`, `"cuda"` or `"auto"`; the returned model is on the CPU.
        log: Callable used for progress messages.

    Returns:
        The trained model (best validation epoch).
    """
    torch.manual_seed(seed)
    dev = resolve_device(device)
    _, _, x_tr, y_tr = _tensors(train_data, geometry)
    _, _, x_va, y_va = _tensors(val_data, geometry)
    model = dm.DynamicsEnsemble(members, hidden, layers, geometry)
    model.set_normalisation(x_tr, y_tr)  # statistics are computed on the CPU
    model.to(dev)
    x_tr, y_tr, x_va, y_va = (t.to(dev) for t in (x_tr, y_tr, x_va, y_va))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = max(1, len(x_tr) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch, lr * 0.01)
    best, best_state = np.inf, None
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps_per_epoch):
            idx = torch.randint(len(x_tr), (members, batch_size), device=dev)
            loss = model.loss(x_tr[idx], y_tr[idx], loss_type)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            total += loss.item() / members
        val = validate(model, x_va, y_va)
        if val["mse"] < best:
            best = val["mse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            dm.save(model, out, epoch=epoch, val=val)
        log(
            f"epoch {epoch + 1:>3}/{epochs} train_nll={total / steps_per_epoch:.3f} "
            f"val_mse={val['mse']:.4f} val_nll={val['nll']:.3f} ({time.time() - t0:.0f}s)"
        )
    model.load_state_dict(best_state)
    return model.cpu().eval()


@torch.no_grad()
def validate(model: dm.DynamicsEnsemble, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Normalised MSE of the ensemble-mean prediction and mean member NLL."""
    model.eval()
    feats = x.unsqueeze(0).expand(model.members, -1, -1).contiguous()
    mean, logvar = model(feats)
    yn = (y - model.y_mean) / model.y_std
    nll = ((mean - yn) ** 2 * torch.exp(-logvar) + logvar).mean()
    mse = ((mean.mean(0) - yn) ** 2).mean()
    return {"mse": float(mse), "nll": float(nll)}
