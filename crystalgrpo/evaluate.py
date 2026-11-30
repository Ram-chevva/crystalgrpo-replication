"""CSP evaluation with the protocol CrystalGRPO reports (inherited from DiffCSP / PXRDGen).

- A candidate counts only if both it and its target pass validity: no two atoms closer than 0.5 A, volume >= 0.1 A^3,
  and (for the shared composition) SMACT charge-neutrality with the Pauling test, alloys allowed.
- Match: pymatgen StructureMatcher(stol=0.5, ltol=0.3, angle_tol=10); RMSE is its normalized RMS displacement.
- MR@1 uses the first candidate per target; MR@k counts a target if any of its k candidates matches.
- Rates are over the full target set (invalid or unmatched = miss). RMSE averages over matched targets only,
  taking the lowest RMSE among matched candidates for @k.
"""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from smact.screening import smact_validity

MATCHER_KW = dict(stol=0.5, ltol=0.3, angle_tol=10)


def structure_valid(s: Structure, cutoff: float = 0.5) -> bool:
    if s.volume < 0.1:
        return False
    d = s.distance_matrix
    np.fill_diagonal(d, cutoff + 10.0)
    return bool(d.min() >= cutoff)


def composition_valid(s: Structure) -> bool:
    try:
        return bool(smact_validity(s.composition, use_pauling_test=True, include_alloys=True))
    except Exception:
        return False


def score_target(item: tuple[list[Structure], Structure]) -> tuple[bool, list[bool], list[float | None]]:
    """(target valid, candidate structure-valid flags, candidate RMSE or None if no match)."""
    candidates, target = item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not (structure_valid(target) and composition_valid(target)):
            return False, [False] * len(candidates), [None] * len(candidates)
        matcher = StructureMatcher(**MATCHER_KW)
        valid, rms = [], []
        for c in candidates:
            v = structure_valid(c)
            r = None
            if v:
                try:
                    out = matcher.get_rms_dist(c, target)
                    r = None if out is None else float(out[0])
                except Exception:
                    r = None
            valid.append(v)
            rms.append(r)
    return True, valid, rms


def evaluate(candidates: list[list[Structure]], targets: list[Structure], n_workers: int | None = None):
    """candidates[i] holds k candidates for targets[i]; candidate 0 is the Top-1 draw.

    Returns (summary dict, per-target records). Uses all Slurm-allocated cores by default.
    """
    if len(candidates) != len(targets):
        raise ValueError("one candidate list per target required")
    k = len(candidates[0])
    n_workers = n_workers or int(os.environ.get("SLURM_CPUS_ON_NODE", "1"))
    items = list(zip(candidates, targets))
    if n_workers == 1:
        results = list(map(score_target, items))
    else:
        with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn")) as ex:
            results = list(ex.map(score_target, items, chunksize=max(1, len(items) // (8 * n_workers))))

    n = len(targets)
    rms1 = [r[2][0] for r in results]
    rmsk = [min((x for x in r[2] if x is not None), default=None) for r in results]
    m1 = [x for x in rms1 if x is not None]
    mk = [x for x in rmsk if x is not None]
    summary = {
        "n_targets": n,
        "k": k,
        "MR@1": 100.0 * len(m1) / n,
        "RMSE@1": float(np.mean(m1)) if m1 else None,
        f"MR@{k}": 100.0 * len(mk) / n,
        f"RMSE@{k}": float(np.mean(mk)) if mk else None,
        "valid_targets_%": 100.0 * sum(r[0] for r in results) / n,
        "valid_candidates_%": 100.0 * sum(sum(r[1]) for r in results) / (n * k),
    }
    records = [{"target_valid": r[0], "valid": r[1], "rmse": r[2]} for r in results]
    return summary, records
