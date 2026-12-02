"""Probabilistic MLP ensemble for Push-T one-step dynamics (PETS-style).

The model maps `(state, action)` to the next state at the env's control rate.
Its state is 7-D: pusher position and velocity, T position and angle (the T's
velocity is not observed by agents, so it is left out). Inputs are
egocentric: the pusher, its velocity and the action target are expressed in
the T's frame, which makes contact geometry the same everywhere in the arena.
Targets are the pusher displacement, next pusher velocity, T displacement (in
the T's frame at the start of the step) and T rotation.

Each member is a Gaussian MLP; members are trained on bootstrap resamples, so
their disagreement signals epistemic uncertainty (e.g. at contact events).

Attributes:
    MODEL_STATE_DIM: Length of the model's state vector.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_STATE_DIM = 7  # agent xy, agent vel xy, block xy, block theta
TARGET_DIM = 7  # d agent xy, next agent vel xy, d block xy (block frame), d theta
FEATURE_DIM = 15
GEOMETRY_FEATURES = 4
PUSHER_RADIUS = 15.0


def _rot(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
    """Rotates `(x, y)` by -theta, i.e. into the frame of a body at angle theta."""
    return c * x + s * y, -s * x + c * y


def _box_sdf(x, y, cx: float, cy: float, hx: float, hy: float) -> torch.Tensor:
    dx, dy = (x - cx).abs() - hx, (y - cy).abs() - hy
    outside = torch.sqrt(dx.clamp_min(0) ** 2 + dy.clamp_min(0) ** 2)
    return outside + torch.maximum(dx, dy).clamp_max(0)


def t_sdf(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Signed distance (pixels) from points in the T's frame to the T's outline.

    The T is a 120x30 crossbar on top of a 30x90 stem (see `agents.scripted`);
    negative inside.
    """
    return torch.minimum(_box_sdf(x, y, 0, 15, 60, 15), _box_sdf(x, y, 0, 75, 15, 45))


def featurize(state: torch.Tensor, action: torch.Tensor, geometry: bool = False) -> torch.Tensor:
    """Builds egocentric model inputs.

    Args:
        state: `(..., >=7)` states; only the first 7 entries are used.
        action: `(..., 2)` pusher targets.
        geometry: Append the pusher's clearance from the T, the outline's normal
            at the pusher, and the action target's clearance (`GEOMETRY_FEATURES`
            extra inputs), so the network need not learn the T's shape.

    Returns:
        `(..., FEATURE_DIM [+ GEOMETRY_FEATURES])` features.
    """
    ax, ay, vx, vy, bx, by, th = (state[..., i] for i in range(7))
    c, s = torch.cos(th), torch.sin(th)
    rel = _rot(ax - bx, ay - by, c, s)  # pusher in the T frame
    vel = _rot(vx, vy, c, s)
    tgt = _rot(action[..., 0] - bx, action[..., 1] - by, c, s)  # action in the T frame
    pull = (action[..., 0] - ax, action[..., 1] - ay)  # PD error in the world frame
    feats = [
        rel[0] / 100, rel[1] / 100, vel[0] / 100, vel[1] / 100, tgt[0] / 100, tgt[1] / 100,
        pull[0] / 100, pull[1] / 100, bx / 256 - 1, by / 256 - 1, c, s,
        ax / 256 - 1, ay / 256 - 1, torch.sqrt(rel[0] ** 2 + rel[1] ** 2) / 100,
    ]  # fmt: skip
    if geometry:
        eps = 1.0
        d = t_sdf(rel[0], rel[1])
        nx = (t_sdf(rel[0] + eps, rel[1]) - t_sdf(rel[0] - eps, rel[1])) / (2 * eps)
        ny = (t_sdf(rel[0], rel[1] + eps) - t_sdf(rel[0], rel[1] - eps)) / (2 * eps)
        gap = ((d - PUSHER_RADIUS) / 50).clamp(-1, 4)
        tgap = ((t_sdf(tgt[0], tgt[1]) - PUSHER_RADIUS) / 50).clamp(-1, 4)
        feats += [gap, nx, ny, tgap]
    return torch.stack(feats, dim=-1)


def targets_from(state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
    """Training targets for transitions `state -> next_state`.

    Args:
        state: `(N, >=7)` states.
        next_state: `(N, >=7)` next states.

    Returns:
        `(N, TARGET_DIM)` targets (see module docstring).
    """
    th = state[:, 6]
    c, s = torch.cos(th), torch.sin(th)
    dbx, dby = _rot(next_state[:, 4] - state[:, 4], next_state[:, 5] - state[:, 5], c, s)
    dth = torch.remainder(next_state[:, 6] - th + math.pi, 2 * math.pi) - math.pi
    return torch.stack(
        [
            next_state[:, 0] - state[:, 0],
            next_state[:, 1] - state[:, 1],
            next_state[:, 2],
            next_state[:, 3],
            dbx,
            dby,
            dth,
        ],
        dim=-1,
    )


def apply_targets(state: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Inverse of `targets_from`: next model state from `state` and predicted targets."""
    th = state[..., 6]
    c, s = torch.cos(th), torch.sin(th)
    # Rotate the T-frame displacement back to the world frame.
    dx = c * pred[..., 4] - s * pred[..., 5]
    dy = s * pred[..., 4] + c * pred[..., 5]
    return torch.stack(
        [
            state[..., 0] + pred[..., 0],
            state[..., 1] + pred[..., 1],
            pred[..., 2],
            pred[..., 3],
            state[..., 4] + dx,
            state[..., 5] + dy,
            th + pred[..., 6],
        ],
        dim=-1,
    )


class EnsembleLinear(nn.Module):
    """`K` independent linear layers evaluated in one batched matmul."""

    def __init__(self, members: int, d_in: int, d_out: int):
        super().__init__()
        bound = 1 / math.sqrt(d_in)
        self.weight = nn.Parameter(torch.empty(members, d_in, d_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(members, 1, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class DynamicsEnsemble(nn.Module):
    """Gaussian MLP ensemble predicting one-step Push-T dynamics.

    Args:
        members: Number of ensemble members.
        hidden: Width of each hidden layer.
        layers: Number of hidden layers.
        geometry: Use the T-geometry input features (see `featurize`).
    """

    def __init__(
        self, members: int = 5, hidden: int = 256, layers: int = 3, geometry: bool = False
    ):
        super().__init__()
        self.members, self.geometry = members, geometry
        self.feature_dim = FEATURE_DIM + (GEOMETRY_FEATURES if geometry else 0)
        dims = [self.feature_dim] + [hidden] * layers
        self.body = nn.ModuleList(EnsembleLinear(members, a, b) for a, b in zip(dims, dims[1:]))
        self.head = EnsembleLinear(members, hidden, 2 * TARGET_DIM)
        self.max_logvar = nn.Parameter(torch.full((1, 1, TARGET_DIM), 0.5))
        self.min_logvar = nn.Parameter(torch.full((1, 1, TARGET_DIM), -10.0))
        self.register_buffer("x_mean", torch.zeros(self.feature_dim))
        self.register_buffer("x_std", torch.ones(self.feature_dim))
        self.register_buffer("y_mean", torch.zeros(TARGET_DIM))
        self.register_buffer("y_std", torch.ones(TARGET_DIM))

    def set_normalisation(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        """Stores input/target statistics from the training set."""
        self.x_mean, self.x_std = features.mean(0), features.std(0).clamp_min(1e-3)
        self.y_mean, self.y_std = targets.mean(0), targets.std(0).clamp_min(1e-3)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicts normalised target mean and log-variance per member.

        Args:
            features: `(K, B, FEATURE_DIM)` raw (unnormalised) features.

        Returns:
            `(mean, logvar)`, each `(K, B, TARGET_DIM)`, in normalised units.
        """
        x = (features - self.x_mean) / self.x_std
        for layer in self.body:
            x = nn.functional.silu(layer(x))
        mean, logvar = self.head(x).chunk(2, dim=-1)
        logvar = self.max_logvar - nn.functional.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + nn.functional.softplus(logvar - self.min_logvar)
        return mean, logvar

    def loss(
        self, features: torch.Tensor, targets: torch.Tensor, loss_type: str = "mse+var"
    ) -> torch.Tensor:
        """Training loss summed over members.

        Args:
            features: `(K, B, feature_dim)` raw features.
            targets: `(K, B, TARGET_DIM)` raw targets.
            loss_type: `"nll"` is the PETS Gaussian negative log-likelihood. It
                can under-fit the mean where the variance is large (hard contact
                events). `"mse+var"` fits the mean by MSE and trains the variance
                head by NLL around the detached mean, so the mean is never
                traded for variance.

        Returns:
            Scalar loss.
        """
        mean, logvar = self.forward(features)
        y = (targets - self.y_mean) / self.y_std
        bounds = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
        if loss_type == "nll":
            nll = ((mean - y) ** 2 * torch.exp(-logvar) + logvar).mean(dim=(1, 2)).sum()
            return nll + bounds
        mse = ((mean - y) ** 2).mean(dim=(1, 2)).sum()
        var_nll = ((mean.detach() - y) ** 2 * torch.exp(-logvar) + logvar).mean(dim=(1, 2)).sum()
        return mse + 0.1 * var_nll + bounds

    @torch.no_grad()
    def predict_targets(
        self, state: torch.Tensor, action: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicts raw-unit targets for every member.

        Args:
            state: `(B, >=7)` states.
            action: `(B, 2)` pusher targets.
            sample: Draw from each member's Gaussian instead of using its mean.

        Returns:
            `(pred, std)`: `(K, B, TARGET_DIM)` predictions and the per-member
            predictive std in raw units.
        """
        feats = featurize(state, action, self.geometry).unsqueeze(0).expand(self.members, -1, -1)
        mean, logvar = self.forward(feats.contiguous())
        std = torch.exp(0.5 * logvar) * self.y_std
        pred = mean * self.y_std + self.y_mean
        if sample:
            pred = pred + std * torch.randn_like(pred)
        return pred, std

    @torch.no_grad()
    def step(self, state: torch.Tensor, action: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """Predicts the next model state.

        Args:
            state: `(B, >=7)` states.
            action: `(B, 2)` pusher targets.
            mode: `"mean"` averages the members' means; `"ts"` picks one member at
                random per sample and samples from it (trajectory-sampling style).

        Returns:
            `(B, 7)` next model states (T angle unwrapped).
        """
        if mode == "mean":
            pred, _ = self.predict_targets(state, action)
            return apply_targets(state[..., :7], pred.mean(0))
        pred, _ = self.predict_targets(state, action, sample=True)
        member = torch.randint(self.members, (state.shape[0],))
        return apply_targets(state[..., :7], pred[member, torch.arange(state.shape[0])])


def save(model: DynamicsEnsemble, path: str | Path, **meta) -> None:
    """Saves weights, normalisation buffers and architecture to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arch = {"members": model.members, "hidden": model.body[0].weight.shape[2]}
    arch["layers"], arch["geometry"] = len(model.body), model.geometry
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "state_dict": state, "meta": meta}, path)


def load(path: str | Path) -> DynamicsEnsemble:
    """Loads a model saved by `save`."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob["arch"].get("kind") == "jump_sde":
        from cs5446_project.dynamics import sde

        return sde.from_blob(blob)
    model = DynamicsEnsemble(**blob["arch"])
    model.load_state_dict(blob["state_dict"])
    return model.eval()


def to_model_state(state: np.ndarray) -> np.ndarray:
    """Slices simulator states `(..., STATE_DIM)` to model states `(..., 7)`."""
    return np.asarray(state)[..., :MODEL_STATE_DIM]
