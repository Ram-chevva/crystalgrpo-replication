"""Joint coordinate-lattice SDE policy built on the pretrained ODE velocity (CrystalGRPO Sec. 4.1, Flow-GRPO).

Written in OMatG's time direction: s runs from SMALL_TIME (base) to BIG_TIME (crystal), step h > 0.
The paper's noise schedule sigma(t) = min(0.2 sqrt(t / (1 - t)), 5) uses t = 1 - s, so here
sigma(s) = min(a sqrt((1 - s) / s), sigma_max) with a = 0.2.

Transition for each field z in {pos, cell}:
    mu   = z + h * drift(z, s)
    z'   = mu + sigma(s) sqrt(h) eps,  eps ~ N(0, I)
    pos' is wrapped into [0, 1) afterwards; the unwrapped proposal is the policy action.

drift options:
  "flowgrpo": Flow-GRPO's correction translated to this time direction,
              drift = u - sigma^2 / (2 (1 - s)) * (z - s u),
              where u is the backbone's annealed velocity. It keeps the ODE's marginals only for a
              standard-normal base distribution; OMatG uses uniform coordinates and a log-normal lattice prior.
  "none":     drift = u (plain Euler-Maruyama around the ODE, as in OMatG-IRL).
With noise_level = 0 both reduce exactly to the deterministic sampler.
"""
from dataclasses import dataclass

import torch

from .backbone import BackboneSpec, time_grid, velocity


@dataclass(frozen=True)
class SDEConfig:
    noise_level: float = 0.2   # a in sigma(s)
    sigma_max: float = 5.0
    drift: str = "flowgrpo"    # "flowgrpo" or "none"

    def __post_init__(self):
        if self.drift not in ("flowgrpo", "none"):
            raise ValueError(f"unknown drift {self.drift!r}")


def sigma(cfg: SDEConfig, s: torch.Tensor) -> torch.Tensor:
    return torch.clamp(cfg.noise_level * torch.sqrt((1.0 - s) / s), max=cfg.sigma_max)


def transition_means(net, spec: BackboneSpec, cfg: SDEConfig, x, s: torch.Tensor, h: torch.Tensor):
    """Means of the Gaussian transitions for pos (sum_atoms, 3) and cell (batch, 3, 3). Differentiable in net."""
    b_pos, b_cell = velocity(net, x, s)
    u_pos = (1.0 + spec.pos_annealing * s) * b_pos
    u_cell = (1.0 + spec.cell_annealing * s) * b_cell
    if cfg.drift == "flowgrpo":
        c = sigma(cfg, s) ** 2 / (2.0 * (1.0 - s))
        d_pos = u_pos - c * (x.pos - s * u_pos)
        d_cell = u_cell - c * (x.cell - s * u_cell)
    else:
        d_pos, d_cell = u_pos, u_cell
    return x.pos + h * d_pos, x.cell + h * d_cell


@torch.no_grad()
def sde_sample(net, spec: BackboneSpec, cfg: SDEConfig, x0, n_points: int, record: bool = False):
    """Stochastic rollout from x0. With record=True also returns, per step, everything needed to re-evaluate the
    same transitions under an updated policy: the state before the step, the sampled noise and the behaviour means."""
    times = time_grid(n_points, x0.pos.device)
    x = x0.clone()
    steps = []
    for i in range(1, n_points):
        s, h = times[i - 1], times[i] - times[i - 1]
        mu_pos, mu_cell = transition_means(net, spec, cfg, x, s, h)
        scale = sigma(cfg, s) * torch.sqrt(h)
        eps_pos, eps_cell = torch.randn_like(mu_pos), torch.randn_like(mu_cell)
        if record:
            steps.append(dict(pos=x.pos.clone(), cell=x.cell.clone(), eps_pos=eps_pos, eps_cell=eps_cell,
                              mu_pos=mu_pos, mu_cell=mu_cell))
        x.pos = torch.remainder(mu_pos + scale * eps_pos, 1.0)
        x.cell = mu_cell + scale * eps_cell
    return (x, steps) if record else x
