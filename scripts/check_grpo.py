"""Checks for the GRPO update before any real training.

1. With theta = pi_old, the log-ratio is 0 at every step (ratio exactly 1).
2. After perturbing theta, our size-normalized log-ratio equals the one computed independently from
   torch.distributions.Normal log-densities of the same stored actions.
3. The reference divergence is non-zero only where the KL schedule is active (Q: early steps, C: all steps),
   and gradients reach the network.
4. Q / C advantages on a toy reward table.
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_scatter import scatter_mean  # noqa: E402

from crystalgrpo.backbone import load_backbone, load_split, sample_prior, time_grid  # noqa: E402
from crystalgrpo.grpo import GRPOConfig, group_advantages, step_terms, surrogate  # noqa: E402
from crystalgrpo.sde import SDEConfig, sde_sample, sigma, transition_means  # noqa: E402


def normal_log_ratio(net, spec, sde_cfg, x0, st, s, h):
    """Size-normalized log pi_theta - log pi_old of the stored actions, from Normal log-densities."""
    x = x0.clone()
    x.pos, x.cell = st["pos"], st["cell"]
    with torch.no_grad():
        mu_pos, mu_cell = transition_means(net, spec, sde_cfg, x, s, h)
    # float64 so that rebuilding the action a = mu_old + scale * eps does not lose precision at small scales
    scale = (sigma(sde_cfg, s) * torch.sqrt(h)).double()
    mu_pos, mu_cell = mu_pos.double(), mu_cell.double()
    old_pos, old_cell = st["mu_pos"].double(), st["mu_cell"].double()
    a_pos = old_pos + scale * st["eps_pos"].double()
    a_cell = old_cell + scale * st["eps_cell"].double()
    N = torch.distributions.Normal
    lp = N(mu_pos, scale).log_prob(a_pos).sum(-1) - N(old_pos, scale).log_prob(a_pos).sum(-1)
    lc = N(mu_cell, scale).log_prob(a_cell).sum((-1, -2)) - N(old_cell, scale).log_prob(a_cell).sum((-1, -2))
    return (scatter_mean(lp, x.batch, dim=0, dim_size=len(x.n_atoms)) + lc / 9.0).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--points", type=int, default=50)
    args = p.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    net, spec = load_backbone(Path("checkpoints/omatg") / args.dataset / "Linear-ODE")
    ref = copy.deepcopy(net).requires_grad_(False)
    sde_cfg = SDEConfig()
    x0 = sample_prior(spec, next(iter(load_split(args.dataset, "train", args.n))))
    _, steps = sde_sample(ref, spec, sde_cfg, x0, args.points, record=True)
    times = time_grid(args.points, x0.pos.device)
    q, c = GRPOConfig(variant="Q"), GRPOConfig(variant="C")

    worst = 0.0
    for t, st in enumerate(steps):
        with torch.no_grad():
            lr_, _ = step_terms(net, ref, spec, sde_cfg, q, x0, st, times[t], times[t + 1] - times[t])
        worst = max(worst, lr_.abs().max().item())
    print(f"1. theta = pi_old: max |log-ratio| over {len(steps)} steps = {worst:.2e}  (should be ~0)")

    with torch.no_grad():
        for prm in net.parameters():
            prm.add_(1e-3 * torch.randn_like(prm))
    diff, kl_q, kl_c = 0.0, [], []
    for t, st in enumerate(steps):
        s, h = times[t], times[t + 1] - times[t]
        with torch.no_grad():
            ours, kq = step_terms(net, ref, spec, sde_cfg, q, x0, st, s, h)
            _, kc = step_terms(net, ref, spec, sde_cfg, c, x0, st, s, h)
        diff = max(diff, (ours - normal_log_ratio(net, spec, sde_cfg, x0, st, s, h)).abs().max().item())
        kl_q.append(kq.mean().item())
        kl_c.append(kc.mean().item())
    print(f"2. perturbed theta: max |ours - Normal log-density ratio| = {diff:.2e}  (should be ~1e-5 or smaller)")
    active_q = [i for i, k in enumerate(kl_q) if k > 0]
    print(f"3. KL non-zero on steps: Q {active_q[0]}..{active_q[-1]} of 0..{len(steps) - 1} "
          f"(s <= 0.4 is steps 0..{int((times[:-1] <= 0.4 + 1e-9).sum()) - 1}), "
          f"C {sum(k > 0 for k in kl_c)}/{len(steps)} steps")

    net.zero_grad()
    t = len(steps) // 2
    log_ratio, kl = step_terms(net, ref, spec, sde_cfg, c, x0, steps[t], times[t], times[t + 1] - times[t])
    adv = torch.linspace(-1, 1, len(log_ratio))
    objective, ratio, _ = surrogate(c, log_ratio, kl, adv)
    (-objective.mean()).backward()
    gnorm = torch.sqrt(sum((prm.grad ** 2).sum() for prm in net.parameters() if prm.grad is not None)).item()
    print(f"   gradient norm through one step: {gnorm:.3e} (should be > 0); ratio range "
          f"[{ratio.min():.4f}, {ratio.max():.4f}]")

    reward = np.array([[0.90, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.95, 0.90, 0.0]])
    matched = reward > 0
    valid = np.array([[True, True, False, True], [True, True, True, True], [True, True, True, True]])
    np.set_printoptions(precision=2, suppress=True)
    print("4. advantages (rows = targets; cand 3 of row 1 valid+unmatched, cand 3 of row 0 invalid):")
    print("   Q:", group_advantages(q, reward, valid, matched).tolist())
    print("   C:", group_advantages(c, reward, valid, matched).tolist())


if __name__ == "__main__":
    main()
