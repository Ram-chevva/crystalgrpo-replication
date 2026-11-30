"""Check the hybrid reward on hand-made candidates for a few training structures.

Per target, the candidates are:
  exact   - the ground truth itself                  -> matched, RMSD 0, same energy  -> reward 1.000
  jitter  - coordinates jittered by ~0.01 (fractional) -> matched, small RMSD, higher E -> reward a bit below 1
  scrambl - coordinates jittered by 0.15              -> usually unmatched            -> reward 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402

from crystalgrpo.backbone import load_split, pick_device, to_pymatgen  # noqa: E402
from crystalgrpo.reward import MaceEnergy, Reward, RewardConfig  # noqa: E402


def jitter(s, scale, rng):
    s = s.copy()
    for i in range(len(s)):
        s.translate_sites([i], rng.normal(0.0, scale, 3), frac_coords=True, to_unit_cell=True)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--n", type=int, default=6)
    args = p.parse_args()

    rng = np.random.default_rng(0)
    device = pick_device()
    targets = to_pymatgen(next(iter(load_split(args.dataset, "train", args.n))))
    mace = MaceEnergy(Path("checkpoints/mace/mace-mp-0-medium.model"), device=device)
    gt = mace.per_atom(targets)
    groups = [[t.copy(), jitter(t, 0.01, rng), jitter(t, 0.15, rng)] for t in targets]

    reward = Reward(RewardConfig(), mace)
    out = reward(groups, targets, gt)
    energy_only = Reward(RewardConfig(mode="energy"), mace)(groups, targets, gt)
    reward.close()

    names = ["exact", "jitter", "scrambl"]
    print(f"device {device}; columns per candidate: reward (RMSD, E - E_GT eV/atom), energy-only reward")
    for i, t in enumerate(targets):
        cells = []
        for j, nm in enumerate(names):
            d = out["rmsd"][i, j]
            de = out["energy"][i, j] - gt[i]
            extra = f"rmsd {d:.3f}, dE {de:+.3f}" if out["matched"][i, j] else "no match"
            cells.append(f"{nm} {out['reward'][i, j]:.3f} ({extra}) | E-only {energy_only['reward'][i, j]:+.2f}")
        print(f"{t.composition.formula.replace(' ', ''):14s} E_GT {gt[i]:7.3f}  " + "   ".join(cells))


if __name__ == "__main__":
    main()
