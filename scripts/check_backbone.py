"""Step 1 check: the OMatG checkpoint loads, and our ODE sampler reproduces OMatG's own integrator exactly.

Also reports a small-sample match rate as a sanity check (not a benchmark number).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher

from crystalgrpo.backbone import load_backbone, load_split, ode_sample, sample_prior, to_pymatgen  # noqa: E402
from omg.si.interpolants import LinearInterpolant, PeriodicLinearInterpolant  # noqa: E402
from omg.si.single_stochastic_interpolant import SingleStochasticInterpolant  # noqa: E402
from omg.si.single_stochastic_interpolant_identity import SingleStochasticInterpolantIdentity  # noqa: E402
from omg.si.stochastic_interpolants import StochasticInterpolants  # noqa: E402


def omatg_reference(spec, n_points):
    """OMatG's own StochasticInterpolants integrator, built from the same settings as train.yaml."""
    pos = SingleStochasticInterpolant(PeriodicLinearInterpolant(), None, None, "ODE", {"method": "euler"},
                                      correct_center_of_mass_motion=True, velocity_annealing_factor=spec.pos_annealing)
    cell = SingleStochasticInterpolant(LinearInterpolant(), None, None, "ODE", {"method": "euler"},
                                       correct_center_of_mass_motion=False, velocity_annealing_factor=spec.cell_annealing)
    return StochasticInterpolants([SingleStochasticInterpolantIdentity(), pos, cell], ["species", "pos", "cell"],
                                  n_points, enable_progress_bar=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--n", type=int, default=32, help="number of test structures")
    p.add_argument("--points", type=int, default=50, help="integration time points (paper: N_t = 50)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    net, spec = load_backbone(Path("checkpoints/omatg") / args.dataset / "Linear-ODE")
    sd = net.state_dict()
    print(f"backbone: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.2f}M params | {spec}")

    targets = next(iter(load_split(args.dataset, "test", args.n)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x0 = sample_prior(spec, targets)

    t0 = time.time()
    ours = ode_sample(net, spec, x0, args.points)
    t_ours = time.time() - t0
    with torch.no_grad():
        ref = omatg_reference(spec, args.points).integrate(x0, net)
    d_pos = torch.remainder(ours.pos - ref.pos + 0.5, 1.0) - 0.5
    print(f"vs OMatG integrator: max |d pos| = {d_pos.abs().max():.2e}, "
          f"max |d cell| = {(ours.cell - ref.cell).abs().max():.2e}  (should be ~1e-6 or smaller)")

    matcher = StructureMatcher(stol=0.5, ltol=0.3, angle_tol=10)
    rms = [matcher.get_rms_dist(g, r) for g, r in zip(to_pymatgen(ours), to_pymatgen(targets))]
    hits = [r[0] for r in rms if r is not None]
    rmse = f"{np.mean(hits):.4f}" if hits else "n/a"
    print(f"ODE/{args.points} on first {args.n} {args.dataset} test structures: "
          f"match {len(hits)}/{args.n}, mean RMSE {rmse}, sampling {t_ours:.1f}s on {torch.get_num_threads()} threads")


if __name__ == "__main__":
    main()
