"""Neural jump-diffusion model of Push-T dynamics (a comparison to the MLP ensemble).

The model is continuous in time inside each control interval. The latent `x(tau)`,
`tau` in `[0, 1]` (one control step, 0.1 s), is the (normalised) change of the
state over the step, i.e. the same targets as `dynamics.model`, and obeys a jump SDE

    dx = f(h, x, tau) dtau + g(h, x, tau) dW + J dN,      N ~ Poisson(lambda(h, x, tau)),

where `h` are the egocentric features of `(state, action)` and jump sizes are
`J ~ Normal(mu(h, x, tau), sigma(h, x, tau)^2)`. The drift models free motion
(pusher PD response, sliding), the jump term models contact events (the T
being kicked, velocity discontinuities), and the diffusion models the rest of
the unresolved noise. `x(1)` is the next-state target.

Training uses the moment equations of the jump diffusion instead of simulating
the latent jumps (they are unobserved): the mean path is integrated by Euler
steps with the mean drift `f + lambda * mu`, and the variance accumulates
`g^2 + lambda * (sigma^2 + mu^2)`. The mean is fitted by MSE and the variance
head by Gaussian NLL around the detached mean (as the ensemble's `mse+var`
loss). `step(..., mode="ts")` instead simulates the SDE with Bernoulli jumps.

Compared to the ensemble this model has one network (no epistemic
uncertainty), but its structure separates a smooth part from a jump part, and
its rate `lambda` is directly inspectable: it should rise when the pusher
touches the T. `contact_rate` exposes it for that check.

The class mirrors the parts of `DynamicsEnsemble` used downstream (`step`,
`predict_targets`, `members`), so `ModelCEMWorker` and `dynamics.evaluate` work
unchanged.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cs5446_project.dynamics import model as dm
from cs5446_project.dynamics.model import TARGET_DIM


class NeuralJumpSDE(nn.Module):
    """One-step Push-T dynamics as a neural jump diffusion.

    Args:
        hidden: Width of the shared network.
        layers: Hidden layers.
        substeps: Euler steps per control interval.
        geometry: Use the T-geometry input features (see `dynamics.model.featurize`).
        max_rate: Upper bound of the jump rate (expected jumps per control step).
    """

    members = 1

    def __init__(
        self,
        hidden: int = 256,
        layers: int = 2,
        substeps: int = 4,
        geometry: bool = False,
        max_rate: float = 5.0,
    ):
        super().__init__()
        self.hidden, self.n_layers = hidden, layers
        self.substeps, self.geometry, self.max_rate = substeps, geometry, max_rate
        self.feature_dim = dm.FEATURE_DIM + (dm.GEOMETRY_FEATURES if geometry else 0)
        dims = [self.feature_dim + TARGET_DIM + 1] + [hidden] * layers
        self.trunk = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.head = nn.Linear(hidden, 4 * TARGET_DIM + 1)
        with torch.no_grad():  # start close to a pure drift model with small noise
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()
            self.head.bias[TARGET_DIM : 2 * TARGET_DIM] = -3.0  # log g
            self.head.bias[3 * TARGET_DIM : 4 * TARGET_DIM] = -3.0  # log sigma
            self.head.bias[-1] = -2.0  # rate logit
        self.register_buffer("x_mean", torch.zeros(self.feature_dim))
        self.register_buffer("x_std", torch.ones(self.feature_dim))
        self.register_buffer("y_mean", torch.zeros(TARGET_DIM))
        self.register_buffer("y_std", torch.ones(TARGET_DIM))

    def set_normalisation(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        """Stores input/target statistics from the training set."""
        self.x_mean, self.x_std = features.mean(0), features.std(0).clamp_min(1e-3)
        self.y_mean, self.y_std = targets.mean(0), targets.std(0).clamp_min(1e-3)

    def _terms(self, feats_n: torch.Tensor, x: torch.Tensor, tau: float):
        """SDE coefficients at latent `x` and time `tau` (all in normalised units)."""
        t = torch.full_like(x[..., :1], tau)
        h = torch.cat([feats_n, x, t], dim=-1)
        for layer in self.trunk:
            h = nn.functional.silu(layer(h))
        out = self.head(h)
        drift, log_g, mu, log_s = out[..., : 4 * TARGET_DIM].chunk(4, dim=-1)
        rate = self.max_rate * torch.sigmoid(out[..., -1:])
        g = torch.exp(log_g.clamp(-6.0, 1.0))
        sigma = torch.exp(log_s.clamp(-6.0, 1.0))
        return drift, g, mu, sigma, rate

    def forward(
        self, features: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrates the SDE over one control step.

        Args:
            features: `(B, feature_dim)` raw features.
            sample: Simulate one stochastic path (Brownian noise and Bernoulli jumps)
                instead of integrating the moment equations.

        Returns:
            `(x, var)`: the normalised target (the mean path, or a sample) and its
            accumulated variance, each `(B, TARGET_DIM)`.
        """
        feats_n = (features - self.x_mean) / self.x_std
        dtau = 1.0 / self.substeps
        x = torch.zeros(features.shape[0], TARGET_DIM, device=features.device)
        var = torch.zeros_like(x)
        for k in range(self.substeps):
            drift, g, mu, sigma, rate = self._terms(feats_n, x, k * dtau)
            if sample:
                jump = (torch.rand_like(rate) < 1.0 - torch.exp(-rate * dtau)).float()
                x = x + drift * dtau + g * dtau**0.5 * torch.randn_like(x)
                x = x + jump * (mu + sigma * torch.randn_like(x))
            else:
                x = x + (drift + rate * mu) * dtau
                var = var + (g**2 + rate * (sigma**2 + mu**2)) * dtau
        return x, var

    def loss(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """MSE of the mean path plus NLL of the variance around the detached mean."""
        mean, var = self.forward(features)
        y = (targets - self.y_mean) / self.y_std
        var = var + 1e-6
        mse = ((mean - y) ** 2).mean()
        nll = (((mean.detach() - y) ** 2) / var + torch.log(var)).mean()
        return mse + 0.1 * nll

    @torch.no_grad()
    def predict_targets(
        self, state: torch.Tensor, action: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw-unit targets and predictive std, shaped `(1, B, TARGET_DIM)` like the ensemble."""
        feats = dm.featurize(state, action, self.geometry)
        x, var = self.forward(feats, sample=sample)
        std = torch.sqrt(var + 1e-6) * self.y_std
        return (x * self.y_std + self.y_mean).unsqueeze(0), std.unsqueeze(0)

    @torch.no_grad()
    def step(self, state: torch.Tensor, action: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """Next model state; `mode="ts"` simulates the jump SDE, otherwise the mean path."""
        pred, _ = self.predict_targets(state, action, sample=(mode != "mean"))
        return dm.apply_targets(state[..., :7], pred[0])

    @torch.no_grad()
    def contact_rate(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Jump rate (expected jumps per control step) at the start of the step, `(B,)`."""
        feats_n = (dm.featurize(state, action, self.geometry) - self.x_mean) / self.x_std
        x = torch.zeros(feats_n.shape[0], TARGET_DIM, device=feats_n.device)
        return self._terms(feats_n, x, 0.0)[-1][..., 0]


def save(model: NeuralJumpSDE, path: str | Path, **meta) -> None:
    """Saves weights and architecture (read back by `dynamics.model.load`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arch = {
        "kind": "jump_sde", "hidden": model.hidden, "layers": model.n_layers,
        "substeps": model.substeps, "geometry": model.geometry, "max_rate": model.max_rate,
    }  # fmt: skip
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "state_dict": state, "meta": meta}, path)


def from_blob(blob: dict) -> NeuralJumpSDE:
    """Rebuilds a model from a checkpoint written by `save`."""
    arch = {k: v for k, v in blob["arch"].items() if k != "kind"}
    model = NeuralJumpSDE(**arch)
    model.load_state_dict(blob["state_dict"])
    return model.eval()


@torch.no_grad()
def validate(model: NeuralJumpSDE, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Normalised MSE of the mean path and Gaussian NLL of the predicted variance."""
    model.eval()
    mse = nll = 0.0
    for i in range(0, len(x), 20_000):  # chunks keep the activations small
        mean, var = model(x[i : i + 20_000])
        yn = (y[i : i + 20_000] - model.y_mean) / model.y_std
        var = var + 1e-6
        mse += float(((mean - yn) ** 2).sum())
        nll += float((((mean - yn) ** 2) / var + torch.log(var)).sum())
    n = len(x) * TARGET_DIM
    return {"mse": mse / n, "nll": nll / n}


def train(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    out: str | Path,
    hidden: int = 256,
    layers: int = 2,
    substeps: int = 4,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    geometry: bool = False,
    device: str = "cpu",
    log=print,
) -> NeuralJumpSDE:
    """Fits a `NeuralJumpSDE`; the best validation epoch is saved to `out` and returned.

    Args:
        train_data: Dataset from `dynamics.data.collect` used for fitting.
        val_data: Held-out dataset used for model selection.
        out: Where to save the best checkpoint.
        hidden, layers, substeps, geometry: Architecture (see `NeuralJumpSDE`).
        epochs: Passes over the training set.
        batch_size: Minibatch size.
        lr: Adam learning rate (cosine-decayed to 1% of it).
        seed: Seed for initialisation and batch sampling.
        device: `"cpu"`, `"cuda"` or `"auto"`; the returned model is on the CPU.
        log: Callable used for progress messages.
    """
    from cs5446_project.rl.td3 import resolve_device

    torch.manual_seed(seed)
    dev = resolve_device(device)

    def tensors(d):
        s, nxt = torch.as_tensor(d["state"]), torch.as_tensor(d["next_state"])
        return dm.featurize(s, torch.as_tensor(d["action"]), geometry), dm.targets_from(s, nxt)

    x_tr, y_tr = tensors(train_data)
    x_va, y_va = tensors(val_data)
    model = NeuralJumpSDE(hidden, layers, substeps, geometry)
    model.set_normalisation(x_tr, y_tr)
    model.to(dev)
    x_tr, y_tr, x_va, y_va = (t.to(dev) for t in (x_tr, y_tr, x_va, y_va))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = max(1, len(x_tr) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps, lr * 0.01)
    best, best_state, t0 = np.inf, None, time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            idx = torch.randint(len(x_tr), (batch_size,), device=dev)
            loss = model.loss(x_tr[idx], y_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            total += loss.item()
        val = validate(model, x_va, y_va)
        if val["mse"] < best:
            best = val["mse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save(model, out, epoch=epoch, val=val)
        log(
            f"epoch {epoch + 1:>3}/{epochs} train_loss={total / steps:.3f} "
            f"val_mse={val['mse']:.4f} val_nll={val['nll']:.3f} ({time.time() - t0:.0f}s)"
        )
    model.load_state_dict(best_state)
    return model.cpu().eval()
