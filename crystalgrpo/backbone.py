"""Pretrained OMatG CSP backbone: checkpoint loading, base distribution, velocity field, deterministic sampler.

Time follows OMatG's convention: t runs from SMALL_TIME (base sample) to BIG_TIME (crystal). CrystalGRPO writes
its equations in the opposite direction (tau = 1 - t); everything in this repo stays in OMatG's direction.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from pymatgen.core import Lattice, Structure
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from omg.datamodule import OMGDataset, StructureDataset
from omg.globals import BIG_TIME, SMALL_TIME
from omg.model.encoders.cspnet_full import CSPNetFull
from omg.model.heads.pass_through import PassThrough
from omg.model.model import Model
from omg.model.model_utils import SinusoidalTimeEmbeddings
from omg.sampler import IndependentSampler
from omg.sampler.cell_distributions import InformedLatticeDistribution
from omg.sampler.position_distributions import UniformPositionDistribution
from omg.sampler.species_distributions import MirrorSpecies

OMG_DATA = Path(__file__).resolve().parents[1] / "third_party" / "OMatG" / "omg" / "data"

_SUPPORTED = {
    "pos": "omg.si.interpolants.PeriodicLinearInterpolant",
    "cell": "omg.si.interpolants.LinearInterpolant",
}


@dataclass(frozen=True)
class BackboneSpec:
    dataset_name: str
    pos_annealing: float   # velocity-annealing factor a in (1 + a t) for fractional coordinates
    cell_annealing: float  # same for the lattice
    native_points: int     # OMatG's integration_time_steps (number of time points, i.e. steps + 1)


def load_backbone(ckpt_dir: str | Path, device: str | torch.device = "cpu") -> tuple[Model, BackboneSpec]:
    """Build CSPNet from an OMatG Linear-ODE CSP checkpoint directory (checkpoint.ckpt + train.yaml)."""
    ckpt_dir = Path(ckpt_dir)
    cfg = yaml.safe_load((ckpt_dir / "train.yaml").read_text())["model"]
    si = cfg["si"]["init_args"]
    if si["data_fields"] != ["species", "pos", "cell"]:
        raise ValueError(f"unexpected data_fields {si['data_fields']}")
    fields = dict(zip(["pos", "cell"], (s["init_args"] for s in si["stochastic_interpolants"][1:])))
    for name, args in fields.items():
        if (args["interpolant"] != _SUPPORTED[name] or args["gamma"] is not None
                or args["differential_equation_type"] != "ODE"):
            raise ValueError(f"unsupported {name} interpolant configuration: {args}")

    spec = BackboneSpec(
        dataset_name=cfg["dataset_name"],
        pos_annealing=float(fields["pos"]["velocity_annealing_factor"]),
        cell_annealing=float(fields["cell"]["velocity_annealing_factor"]),
        native_points=int(si["integration_time_steps"]),
    )

    net = Model(encoder=CSPNetFull(), head=PassThrough(), time_embedder=SinusoidalTimeEmbeddings(dim=256))
    state = torch.load(ckpt_dir / "checkpoint.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return net.to(device).eval(), spec


class IndexedOMGDataset(OMGDataset):
    """OMGDataset whose items carry their position in the split as `idx` (batched to shape (batch,))."""

    def get(self, idx: int):
        data = super().get(idx)
        data.idx = torch.tensor(idx)
        return data


def load_split(dataset_name: str, split: str, batch_size: int, shuffle: bool = False,
               limit: int | None = None) -> DataLoader:
    """DataLoader over OMatG's bundled LMDB split, fractional coordinates, float32 (as in training).

    Each batch has `idx`, the structures' positions in the split (used to look up cached ground-truth energies).
    limit keeps only the first `limit` structures of the split (for quick checks).
    """
    ds = StructureDataset(file_path=str(OMG_DATA / dataset_name / f"{split}.lmdb"),
                          floating_point_precision="32-true", lazy_storage=True, niggli_reduce=False)
    data = IndexedOMGDataset(ds)
    if limit is not None:
        data = Subset(data, range(min(limit, len(data))))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)


def sample_prior(spec: BackboneSpec, targets) -> object:
    """Base sample for a batch of targets: same species, uniform fractional coords, dataset-informed lattice."""
    sampler = IndependentSampler(species_distribution=MirrorSpecies(),
                                 pos_distribution=UniformPositionDistribution(),
                                 cell_distribution=InformedLatticeDistribution(spec.dataset_name))
    device = targets.pos.device  # PyG .to() moves a batch in place, so the sampler gets a CPU copy
    return sampler.sample_p_0(targets.clone().to("cpu")).to(device)


def velocity(net: Model, x, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw (un-annealed) velocities b_pos (sum_atoms, 3) and b_cell (batch, 3, 3) at scalar time t."""
    out = net(x, t.reshape(1).expand(len(x.n_atoms)))
    return out["pos_b"], out["cell_b"]


def time_grid(n_points: int, device) -> torch.Tensor:
    """OMatG's integration grid: n_points times from SMALL_TIME to BIG_TIME, i.e. n_points - 1 Euler steps."""
    return torch.linspace(SMALL_TIME, BIG_TIME, n_points, device=device)


@torch.no_grad()
def ode_sample(net: Model, spec: BackboneSpec, x0, n_points: int):
    """Deterministic Euler integration with the backbone's velocity annealing, matching OMatG's own sampler."""
    times = time_grid(n_points, x0.pos.device)
    x = x0.clone()
    for i in range(1, n_points):
        t, dt = times[i - 1], times[i] - times[i - 1]
        b_pos, b_cell = velocity(net, x, t)
        x.pos = torch.remainder(x.pos + (1.0 + spec.pos_annealing * t) * b_pos * dt, 1.0)
        x.cell = x.cell + (1.0 + spec.cell_annealing * t) * b_cell * dt
    return x


def to_pymatgen(batch) -> list[Structure]:
    """Convert a batched OMGData (fractional coordinates) to pymatgen Structures."""
    cell = batch.cell.detach().double().cpu().numpy()  # copies only; the batch stays on its device
    pos = batch.pos.detach().double().cpu().numpy()
    species = batch.species.detach().cpu().tolist()
    ptr = batch.ptr.detach().cpu().tolist()
    return [Structure(Lattice(cell[i]), species[ptr[i]:ptr[i + 1]], pos[ptr[i]:ptr[i + 1]], coords_are_cartesian=False)
            for i in range(len(ptr) - 1)]


def pick_device() -> str:
    """'cuda' if this node has a usable GPU, else 'cpu'. Skips the CUDA probe on GPU-less nodes, where torch
    otherwise prints a "Can't initialize NVML" warning."""
    import warnings
    if not Path("/dev/nvidiactl").exists():
        return "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return "cuda" if torch.cuda.is_available() else "cpu"
