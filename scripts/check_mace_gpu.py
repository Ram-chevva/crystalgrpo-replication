"""GPU MACE (torch-sim, the path rewards use during training) must reproduce the CPU energies in the GT cache.

A broken GPU path would not crash training: failed energies become NaN, which the reward silently turns into the
worst energy score. Exits non-zero on any mismatch, so a job script can stop before training.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402

from crystalgrpo.backbone import load_split, pick_device, to_pymatgen  # noqa: E402
from crystalgrpo.reward import MaceEnergy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--tol", type=float, default=1e-4, help="max allowed |GPU - CPU| in eV/atom")
    args = p.parse_args()
    if pick_device() != "cuda":
        sys.exit("check_mace_gpu: no GPU on this node")

    structures = []
    for batch in load_split(args.dataset, "train", 256, limit=args.n):
        structures += to_pymatgen(batch)
    cpu = np.load(ROOT / "cache" / f"{args.dataset}_train_gt_energy.npy")[:len(structures)]
    gpu = MaceEnergy(ROOT / "checkpoints/mace/mace-mp-0-medium.model", device="cuda").per_atom(structures)

    nan_mismatch = int((np.isnan(cpu) != np.isnan(gpu)).sum())
    both = np.isfinite(cpu) & np.isfinite(gpu)
    diff = float(np.abs(cpu[both] - gpu[both]).max()) if both.any() else float("nan")
    ok = nan_mismatch == 0 and both.any() and diff <= args.tol
    print(f"MACE GPU vs CPU cache, {args.dataset} first {len(structures)}: max |diff| {diff:.2e} eV/atom, "
          f"NaN mismatches {nan_mismatch} -> {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
