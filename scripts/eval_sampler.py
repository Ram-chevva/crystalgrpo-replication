"""Sample k candidates per target with the pretrained backbone (or a fine-tuned policy) and score them.

--sampler ode : deterministic sampler, the paper's "ODE/50" control (OMatG MP-20: MR@1 63.59, MR@20 74.76)
--sampler sde : stochastic sampler,   the paper's "SDE/50" control (OMatG MP-20: MR@1 63.43, MR@20 74.22)
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from crystalgrpo.backbone import (load_backbone, load_split, ode_sample, pick_device, sample_prior,  # noqa: E402
                                  to_pymatgen)
from crystalgrpo.evaluate import evaluate  # noqa: E402
from crystalgrpo.sde import SDEConfig, sde_sample  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=None, help="first n targets only (default: whole split)")
    p.add_argument("--k", type=int, default=20, help="candidates per target")
    p.add_argument("--points", type=int, default=50, help="integration time points (paper: N_t = 50)")
    p.add_argument("--sampler", choices=["ode", "sde"], default="ode")
    p.add_argument("--noise", type=float, default=0.2, help="SDE noise level a (paper: 0.2)")
    p.add_argument("--drift", choices=["flowgrpo", "none"], default="flowgrpo")
    p.add_argument("--pos-anneal", type=float, default=None, help="override coordinate velocity annealing factor")
    p.add_argument("--cell-anneal", type=float, default=None, help="override lattice velocity annealing factor")
    p.add_argument("--policy", default=None, help="fine-tuned weights saved by train.py (default: pretrained)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="json file for summary + per-target records")
    p.add_argument("--save", default=None, help="jsonl file: every candidate per target (cell, atomic numbers, fractional coordinates)")
    args = p.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    net, spec = load_backbone(Path("checkpoints/omatg") / args.dataset / "Linear-ODE", device)
    if args.policy:
        net.load_state_dict(torch.load(args.policy, map_location=device, weights_only=False)["model"])
    if args.pos_anneal is not None:
        spec = dataclasses.replace(spec, pos_annealing=args.pos_anneal)
    if args.cell_anneal is not None:
        spec = dataclasses.replace(spec, cell_annealing=args.cell_anneal)
    cfg = SDEConfig(noise_level=args.noise, drift=args.drift)

    def sample(x0):
        if args.sampler == "ode":
            return ode_sample(net, spec, x0, args.points)
        return sde_sample(net, spec, cfg, x0, args.points)

    t0 = time.time()
    targets, candidates = [], []
    for batch in load_split(args.dataset, args.split, args.batch, limit=args.n):
        batch = batch.to(device)
        cands = [[] for _ in range(len(batch.n_atoms))]
        for _ in range(args.k):
            for i, s in enumerate(to_pymatgen(sample(sample_prior(spec, batch)))):
                cands[i].append(s)
        targets += to_pymatgen(batch)
        candidates += cands
    t_gen = time.time() - t0
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w") as fh:
            for i, cs in enumerate(candidates):
                fh.write(json.dumps(dict(idx=i, structures=[dict(
                    l=np.round(s.lattice.matrix, 5).tolist(), z=[int(a) for a in s.atomic_numbers],
                    x=np.round(s.frac_coords, 5).tolist()) for s in cs])) + "\n")

    t0 = time.time()
    summary, records = evaluate(candidates, targets)
    summary.update(dataset=args.dataset, split=args.split, points=args.points, sampler=args.sampler,
                   policy=args.policy or "pretrained",
                   pos_anneal=spec.pos_annealing, cell_anneal=spec.cell_annealing,
                   seed=args.seed, device=device, generation_s=round(t_gen, 1),
                   evaluation_s=round(time.time() - t0, 1))
    if args.sampler == "sde":
        summary.update(noise=args.noise, drift=args.drift)
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "records": records}))


if __name__ == "__main__":
    main()
