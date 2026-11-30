"""Cache the per-atom MACE-MP-0 medium energy of every structure in a split (NaN where MACE fails).

GPU node: one batched torch-sim pass. CPU node: one MACE copy per allocated core.
Output: cache/<dataset>_<split>_gt_energy.npy, aligned with the split's order (batch.idx).
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402

from crystalgrpo.backbone import load_split, pick_device, to_pymatgen  # noqa: E402

MODEL = Path(__file__).resolve().parents[1] / "checkpoints" / "mace" / "mace-mp-0-medium.model"
_worker_mace = None


def _init_worker():
    global _worker_mace
    import torch
    torch.set_num_threads(1)
    from crystalgrpo.reward import MaceEnergy
    _worker_mace = MaceEnergy(MODEL, device="cpu")


def _energies(chunk):
    return _worker_mace.per_atom(chunk)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=None, help="first n structures only (for testing)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out = Path(args.out or f"cache/{args.dataset}_{args.split}_gt_energy.npy")
    structures = []
    for batch in load_split(args.dataset, args.split, 1024, limit=args.limit):
        structures += to_pymatgen(batch)
    n = len(structures)
    device = pick_device()
    t0 = time.time()
    if device == "cuda":
        from crystalgrpo.reward import MaceEnergy
        energy = MaceEnergy(MODEL, device="cuda").per_atom(structures)
        workers = 1
    else:
        workers = int(os.environ.get("SLURM_CPUS_ON_NODE", "1"))
        size = max(1, min(64, n // (4 * workers)))
        chunks = [structures[i:i + size] for i in range(0, n, size)]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker) as ex:
            energy = np.concatenate(list(ex.map(_energies, chunks)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, energy)
    ok = np.isfinite(energy)
    print(f"{args.dataset} {args.split}: {n} structures, {int((~ok).sum())} MACE failures, "
          f"mean {np.nanmean(energy):.3f} eV/atom, range [{np.nanmin(energy):.2f}, {np.nanmax(energy):.2f}] | "
          f"{device} x{workers}, {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
