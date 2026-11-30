"""CSP-aligned hybrid reward (CrystalGRPO Sec. 4.2 and Appendix 10.1).

Per candidate g of target X_GT:
    m_g   = StructureMatcher(stol=0.5, ltol=0.3, angle_tol=10) match, on the evaluation's validity checks
    d_g   = normalized RMS displacement of the match
    S_g   = exp(-d_g / tau) if m_g else 0                                   tau = 0.5
    eps   = clip(E_MACE / N, -30, 3);  invalid structure or MACE failure -> 3   (eV/atom, MACE-MP-0 medium)
    dE    = clip(eps - eps_GT, -15, 3)   (falls back to eps if eps_GT is not finite)
    hybrid: Q_E = clip(-dE / E0, -1, 1),  R = K_S * S * (1 + K_E * Q_E)       K_S = 1, K_E = 0.05, E0 = 0.5
    energy: R = -dE
Unmatched candidates get exactly zero hybrid reward, so MACE is only evaluated where it changes the result.
"""
import contextlib
import io
import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from .evaluate import score_target


@contextlib.contextmanager
def _quiet():
    """Silence warnings, logging and Python-level prints from third-party model loading."""
    buf = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            yield
        finally:
            logging.disable(logging.NOTSET)


class MaceEnergy:
    """Per-atom MACE energies (eV/atom), NaN where evaluation fails.

    cuda: batched with torch-sim, the same path OMatG-IRL uses. cpu: ASE calculator, one structure at a time.
    """

    def __init__(self, model_path: str | Path, device: str = "cpu", dtype: str = "float64",
                 max_memory_scaler: float | None = None):
        self.device = device
        self.dtype = torch.float64 if dtype == "float64" else torch.float32
        with _quiet():
            from mace.calculators import mace_mp
            if device == "cuda":
                from torch_sim.autobatching import BinningAutoBatcher
                from torch_sim.models.mace import MaceModel
                raw = mace_mp(model=str(model_path), device="cuda", default_dtype=dtype, return_raw_model=True)
                self._model = MaceModel(model=raw, device=torch.device("cuda"), dtype=self.dtype,
                                        compute_forces=False, compute_stress=False)
                self._batcher = BinningAutoBatcher(model=self._model, max_memory_scaler=max_memory_scaler,
                                                   memory_scales_with="n_atoms_x_density")
            else:
                self._calc = mace_mp(model=str(model_path), device="cpu", default_dtype=dtype)
        torch.set_default_dtype(torch.float32)  # mace_mp changes the global default dtype

    def per_atom(self, structures: list[Structure]) -> np.ndarray:
        out = np.full(len(structures), np.nan)
        if not structures:
            return out
        atoms = [AseAtomsAdaptor.get_atoms(s) for s in structures]
        if self.device == "cuda":
            from torch_sim import static
            with _quiet():
                try:
                    res = static(system=atoms, model=self._model, autobatcher=self._batcher)
                    out[:] = [float(r["potential_energy"][0]) / len(a) for r, a in zip(res, atoms)]
                except Exception:
                    for i, a in enumerate(atoms):
                        try:
                            out[i] = float(static(system=[a], model=self._model)[0]["potential_energy"][0]) / len(a)
                        except Exception:
                            pass
        else:
            torch.set_default_dtype(self.dtype)
            try:
                with _quiet():
                    for i, a in enumerate(atoms):
                        try:
                            a.calc = self._calc
                            out[i] = a.get_potential_energy() / len(a)
                        except Exception:
                            pass
            finally:
                torch.set_default_dtype(torch.float32)
        out[~np.isfinite(out)] = np.nan
        return out


@dataclass(frozen=True)
class RewardConfig:
    mode: str = "hybrid"          # "hybrid" (main Q/C results) or "energy" (energy-only ablation)
    k_s: float = 1.0
    k_e: float = 0.05
    tau: float = 0.5              # geometric decay scale of the recovery score
    e0: float = 0.5               # eV/atom normalization of the energy-quality score
    eps_bounds: tuple = (-30.0, 3.0)
    delta_bounds: tuple = (-15.0, 3.0)

    def __post_init__(self):
        if self.mode not in ("hybrid", "energy"):
            raise ValueError(f"unknown reward mode {self.mode!r}")


class Reward:
    """Scores groups of candidates against their targets. Matching runs in a persistent pool on the Slurm cores."""

    def __init__(self, cfg: RewardConfig, mace: MaceEnergy, n_workers: int | None = None):
        self.cfg = cfg
        self.mace = mace
        n_workers = n_workers or int(os.environ.get("SLURM_CPUS_ON_NODE", "1"))
        self._pool = ProcessPoolExecutor(n_workers, mp_context=get_context("spawn")) if n_workers > 1 else None
        self._n_workers = n_workers

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()

    def __call__(self, groups: list[list[Structure]], targets: list[Structure],
                 gt_energy: np.ndarray) -> dict[str, np.ndarray]:
        """groups[i]: the G candidates for targets[i]; gt_energy[i]: cached per-atom MACE energy of targets[i].

        Returns (T, G) arrays: reward, valid, matched, rmsd (NaN if unmatched), energy (NaN if not evaluated).
        """
        items = list(zip(groups, targets))
        if self._pool is None:
            results = list(map(score_target, items))
        else:
            results = list(self._pool.map(score_target, items,
                                          chunksize=max(1, len(items) // (4 * self._n_workers))))
        valid = np.array([[r[0] and v for v in r[1]] for r in results], dtype=bool)
        rmsd = np.array([[np.nan if x is None else x for x in r[2]] for r in results], dtype=float)
        matched = np.isfinite(rmsd)

        need = matched if self.cfg.mode == "hybrid" else valid
        energy = np.full(valid.shape, np.nan)
        rows, cols = np.nonzero(need)
        energy[rows, cols] = self.mace.per_atom([groups[r][c] for r, c in zip(rows, cols)])

        lo, hi = self.cfg.eps_bounds
        eps = np.where(valid & np.isfinite(energy), np.clip(energy, lo, hi), hi)
        gt = np.asarray(gt_energy, dtype=float)[:, None]
        delta = np.where(np.isfinite(gt), eps - gt, eps)
        delta = np.clip(delta, *self.cfg.delta_bounds)

        if self.cfg.mode == "hybrid":
            score = np.where(matched, np.exp(-np.nan_to_num(rmsd) / self.cfg.tau), 0.0)
            quality = np.clip(-delta / self.cfg.e0, -1.0, 1.0)
            reward = self.cfg.k_s * score * (1.0 + self.cfg.k_e * quality)
        else:
            reward = -delta
        return dict(reward=reward, valid=valid, matched=matched, rmsd=rmsd, energy=energy)
