"""Step 3 check for the SDE sampler.

1. noise 0 must reproduce the deterministic sampler exactly (both drift options).
2. with noise, two seeds must give different structures, and the recorded transitions must be self-consistent:
   next state = wrap(mu + sigma sqrt(h) eps).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from crystalgrpo.backbone import load_backbone, load_split, ode_sample, sample_prior, time_grid  # noqa: E402
from crystalgrpo.sde import SDEConfig, sde_sample, sigma  # noqa: E402


def torus_diff(a, b):
    return (torch.remainder(a - b + 0.5, 1.0) - 0.5).abs().max().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--points", type=int, default=50)
    args = p.parse_args()

    net, spec = load_backbone(Path("checkpoints/omatg") / args.dataset / "Linear-ODE")
    targets = next(iter(load_split(args.dataset, "test", args.n)))
    torch.manual_seed(0)
    np.random.seed(0)
    x0 = sample_prior(spec, targets)
    ode = ode_sample(net, spec, x0, args.points)

    for drift in ("flowgrpo", "none"):
        x = sde_sample(net, spec, SDEConfig(noise_level=0.0, drift=drift), x0, args.points)
        print(f"noise 0, drift {drift:8s}: max |d pos| = {torus_diff(x.pos, ode.pos):.2e}, "
              f"max |d cell| = {(x.cell - ode.cell).abs().max():.2e}  (should be 0)")

    cfg = SDEConfig()
    torch.manual_seed(1)
    a, steps = sde_sample(net, spec, cfg, x0, args.points, record=True)
    torch.manual_seed(2)
    b = sde_sample(net, spec, cfg, x0, args.points)
    print(f"noise {cfg.noise_level}, drift {cfg.drift}: seeds 1 vs 2 differ by max |d pos| = {torus_diff(a.pos, b.pos):.3f}"
          f" (should be > 0)")

    times = time_grid(args.points, x0.pos.device)
    worst = 0.0
    for i, st in enumerate(steps):
        s, h = times[i], times[i + 1] - times[i]
        nxt = steps[i + 1] if i + 1 < len(steps) else dict(pos=a.pos, cell=a.cell)
        scale = sigma(cfg, s) * torch.sqrt(h)
        worst = max(worst, torus_diff(nxt["pos"], st["mu_pos"] + scale * st["eps_pos"]),
                    (nxt["cell"] - (st["mu_cell"] + scale * st["eps_cell"])).abs().max().item())
    print(f"recorded {len(steps)} transitions, max reconstruction error {worst:.2e} (should be ~1e-6 or smaller)")
    print("sigma at first / middle / last step:",
          [round(sigma(cfg, times[j]).item(), 3) for j in (0, len(times) // 2, len(times) - 2)])


if __name__ == "__main__":
    main()
