"""Minimal TD3 (twin delayed DDPG) with an optional behaviour-cloning regulariser."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Maps `"auto"` to CUDA when available (else CPU); other values pass through."""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def mlp(d_in: int, d_out: int, hidden: int = 256, layers: int = 2) -> nn.Sequential:
    """ReLU MLP with `layers` hidden layers."""
    dims = [d_in] + [hidden] * layers
    mods: list[nn.Module] = []
    for a, b in zip(dims, dims[1:]):
        mods += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*mods, nn.Linear(dims[-1], d_out))


class Actor(nn.Module):
    """Deterministic policy with tanh outputs in `[-1, 1]`."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden, layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class Critic(nn.Module):
    """Twin Q networks."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden, layers)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden, layers)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_only(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1)


@dataclass
class TD3Config:
    """TD3 hyper-parameters.

    Attributes:
        gamma: Discount.
        tau: Polyak rate of the target networks.
        policy_noise: Std of the target-policy smoothing noise.
        noise_clip: Clip of that noise.
        policy_delay: Actor/target update period in critic updates.
        lr_actor: Actor learning rate.
        lr_critic: Critic learning rate.
        hidden: Hidden width.
        layers: Hidden layers.
        q_clip: Targets are clipped to `[-q_clip, q_clip]` (guards against divergence
            when the reward is unbounded below).
    """

    gamma: float = 0.98
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    hidden: int = 256
    layers: int = 2
    q_clip: float = 1e3


class TD3:
    """TD3 learner for actions in `[-1, 1]^act_dim`.

    Args:
        obs_dim: Observation size.
        act_dim: Action size.
        config: Hyper-parameters.
        device: Where the networks live (`"cpu"`, `"cuda"` or `"auto"`). Inputs and
            outputs of `act` and `update` stay on whatever device the caller uses;
            they are moved internally. Checkpoints are always saved on the CPU.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: TD3Config | None = None,
        device: str | torch.device = "cpu",
    ):
        self.cfg = config or TD3Config()
        c = self.cfg
        self.device = resolve_device(device)
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.actor = Actor(obs_dim, act_dim, c.hidden, c.layers).to(self.device)
        self.critic = Critic(obs_dim, act_dim, c.hidden, c.layers).to(self.device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=c.lr_actor)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=c.lr_critic)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray | torch.Tensor, noise: float = 0.0) -> np.ndarray:
        """Action for one observation, optionally with Gaussian exploration noise."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor(o)[0]
        if noise > 0:
            a = (a + noise * torch.randn_like(a)).clamp(-1.0, 1.0)
        return a.cpu().numpy()

    @torch.no_grad()
    def pi(self, obs: torch.Tensor) -> torch.Tensor:
        """Batched actor output, returned on the device of `obs`."""
        return self.actor(obs.to(self.device)).to(obs.device)

    def update(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        bc_weight: float = 0.0,
        bc_act: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """One critic step, and (every `policy_delay`) an actor step.

        Args:
            obs, act, rew, next_obs, done: A batch; `done` is 1 where the next
                state is terminal (no bootstrapping).
            update_actor: Set False to train the critic alone (critic warm-up).
            bc_weight: TD3+BC weight; the actor loss gains
                `bc_weight * mse(actor(obs), bc_act)` and the Q term is
                normalised by `mean|Q|`.
            bc_act: Demonstrator actions for the BC term.

        Returns:
            Scalar diagnostics.
        """
        c = self.cfg
        obs, act, rew, next_obs, done = (x.to(self.device) for x in (obs, act, rew, next_obs, done))
        if bc_act is not None:
            bc_act = bc_act.to(self.device)
        with torch.no_grad():
            noise = (torch.randn_like(act) * c.policy_noise).clamp(-c.noise_clip, c.noise_clip)
            next_act = (self.actor_t(next_obs) + noise).clamp(-1.0, 1.0)
            tq = torch.minimum(*self.critic_t(next_obs, next_act))
            target = (rew + c.gamma * (1.0 - done) * tq).clamp(-c.q_clip, c.q_clip)
        q1, q2 = self.critic(obs, act)
        loss_c = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.opt_c.zero_grad()
        loss_c.backward()
        self.opt_c.step()
        self.updates += 1
        info = {"critic_loss": loss_c.item(), "q": q1.mean().item()}

        if update_actor and self.updates % c.policy_delay == 0:
            pi = self.actor(obs)
            q = self.critic.q1_only(obs, pi)
            if bc_weight > 0 and bc_act is not None:
                lam = 1.0 / q.abs().mean().detach().clamp_min(1e-6)
                loss_a = -lam * q.mean() + bc_weight * nn.functional.mse_loss(pi, bc_act)
            else:
                loss_a = -q.mean()
            self.opt_a.zero_grad()
            loss_a.backward()
            self.opt_a.step()
            info["actor_loss"] = loss_a.item()
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                    for p, tp in zip(net.parameters(), tgt.parameters()):
                        tp.mul_(1 - c.tau).add_(c.tau * p)
        return info

    def state_dict(self) -> dict:
        """Everything needed to resume or deploy."""

        def cpu(module: nn.Module) -> dict:
            return {k: v.detach().cpu() for k, v in module.state_dict().items()}

        return {
            "actor": cpu(self.actor),
            "critic": cpu(self.critic),
            "actor_t": cpu(self.actor_t),
            "critic_t": cpu(self.critic_t),
            "dims": (self.obs_dim, self.act_dim),
            "config": self.cfg.__dict__,
        }

    def load_state_dict(self, blob: dict) -> None:
        """Restores a `state_dict()`."""
        self.actor.load_state_dict(blob["actor"])
        self.critic.load_state_dict(blob["critic"])
        self.actor_t.load_state_dict(blob["actor_t"])
        self.critic_t.load_state_dict(blob["critic_t"])

    @classmethod
    def from_state_dict(cls, blob: dict, device: str | torch.device = "cpu") -> TD3:
        """Rebuilds a learner from `state_dict()` on `device`."""
        agent = cls(*blob["dims"], TD3Config(**blob["config"]), device=device)
        agent.load_state_dict(blob)
        return agent


def save_policy(path: str | Path, **parts: dict) -> None:
    """Saves named `TD3.state_dict()` blobs (e.g. `child=..., parent=...`) to one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(parts, path)


def load_policy(path: str | Path) -> dict[str, dict]:
    """Loads blobs written by `save_policy`."""
    return torch.load(path, map_location="cpu", weights_only=False)
