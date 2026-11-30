"""CrystalGRPO policy optimization (Sec. 4.1, 4.3, Appendix 9-10), in OMatG's time direction.

Per stored transition (structure g, step t) of a rollout from the behaviour policy pi_old:
    residual under theta:   eps_theta = eps + (mu_old - mu_theta) / (sigma sqrt(h))
    size-normalized log-ratio:
        l = mean_atoms 1/2 (|eps_F|^2 - |eps_F_theta|^2) + 1/(2*9) (|eps_L|^2 - |eps_L_theta|^2)
    r = exp(clip(l, -c_r, c_r))
    size-normalized reference divergence:
        D = (mean_atoms |mu_F_theta - mu_F_ref|^2 + 1/9 |mu_L_theta - mu_L_ref|^2) / (2 sigma^2 h)
    objective: mean_{g,t} [ min(r A, clip(r, 1-eps, 1+eps) A) - beta w_t D ]

Variants:
    Q: A = group-normalized reward;                        w_t = 1 for the early high-noise steps only
       (paper: t >= 0.6 in its time direction, i.e. s <= 0.4 here)
    C: A = max(A, 0) for valid but unmatched candidates;   w_t = 1 for every step
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch_scatter import scatter_mean

from .sde import SDEConfig, sigma, transition_means


@dataclass(frozen=True)
class GRPOConfig:
    variant: str = "Q"            # "Q" (single-draw) or "C" (coverage-preserving)
    ppo_clip: float = 0.2         # paper
    adv_clip: float = 5.0         # paper: advantages clipped to [-5, 5]
    adv_eps: float = 1e-4         # std floor in group normalization (as in Flow-GRPO)
    log_ratio_clip: float = 5.0   # c_r; paper gives no value, used only as a numerical guard
    beta: float = 0.04            # KL weight; paper gives no value, Flow-GRPO's default
    kl_s_max_q: float = 0.4       # Q: KL active for s <= 0.4 (paper: t >= 0.6)

    def __post_init__(self):
        if self.variant not in ("Q", "C"):
            raise ValueError(f"unknown variant {self.variant!r}")

    def kl_active(self, s: float) -> bool:
        return self.variant == "C" or s <= self.kl_s_max_q + 1e-9


def group_advantages(cfg: GRPOConfig, reward: np.ndarray, valid: np.ndarray, matched: np.ndarray) -> np.ndarray:
    """(T, G) rewards -> (T, G) advantages, normalized within each target's group of G rollouts."""
    mean = reward.mean(axis=1, keepdims=True)
    std = reward.std(axis=1, keepdims=True)
    adv = np.clip((reward - mean) / (std + cfg.adv_eps), -cfg.adv_clip, cfg.adv_clip)
    if cfg.variant == "C":
        protect = valid & ~matched
        adv = np.where(protect, np.maximum(adv, 0.0), adv)
    return adv


def step_terms(net, ref_net, spec, sde_cfg: SDEConfig, grpo_cfg: GRPOConfig, x, step: dict,
               s: torch.Tensor, h: torch.Tensor):
    """Per-structure log-ratio l (B,) and reference divergence D (B,) for one stored transition of a batch x.

    x carries the batch layout (species, batch, n_atoms); its pos/cell are replaced by the stored state.
    D is zero (and the reference model is not evaluated) where the KL schedule is inactive.
    """
    x = x.clone()
    x.pos, x.cell = step["pos"], step["cell"]
    mu_pos, mu_cell = transition_means(net, spec, sde_cfg, x, s, h)
    scale = sigma(sde_cfg, s) * torch.sqrt(h)

    eps_pos_theta = step["eps_pos"] + (step["mu_pos"] - mu_pos) / scale
    eps_cell_theta = step["eps_cell"] + (step["mu_cell"] - mu_cell) / scale
    l_pos = scatter_mean(0.5 * ((step["eps_pos"] ** 2).sum(-1) - (eps_pos_theta ** 2).sum(-1)), x.batch,
                         dim=0, dim_size=len(x.n_atoms))
    l_cell = 0.5 * ((step["eps_cell"] ** 2).sum((-1, -2)) - (eps_cell_theta ** 2).sum((-1, -2))) / 9.0
    log_ratio = l_pos + l_cell

    if grpo_cfg.kl_active(float(s)):
        with torch.no_grad():
            ref_pos, ref_cell = transition_means(ref_net, spec, sde_cfg, x, s, h)
        d_pos = scatter_mean(((mu_pos - ref_pos) ** 2).sum(-1), x.batch, dim=0, dim_size=len(x.n_atoms))
        d_cell = ((mu_cell - ref_cell) ** 2).sum((-1, -2)) / 9.0
        kl = (d_pos + d_cell) / (2.0 * scale ** 2)
    else:
        kl = torch.zeros_like(log_ratio)
    return log_ratio, kl


def surrogate(grpo_cfg: GRPOConfig, log_ratio: torch.Tensor, kl: torch.Tensor, adv: torch.Tensor):
    """Per-structure objective terms (to be maximized), plus diagnostics."""
    ratio = torch.exp(torch.clamp(log_ratio, -grpo_cfg.log_ratio_clip, grpo_cfg.log_ratio_clip))
    clipped = torch.clamp(ratio, 1.0 - grpo_cfg.ppo_clip, 1.0 + grpo_cfg.ppo_clip)
    policy = torch.minimum(ratio * adv, clipped * adv)
    objective = policy - grpo_cfg.beta * kl
    clip_frac = ((ratio - 1.0).abs() > grpo_cfg.ppo_clip).float()
    return objective, ratio.detach(), clip_frac
