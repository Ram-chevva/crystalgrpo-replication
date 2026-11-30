"""CrystalGRPO training loop (paper Algorithms 1 and 2) on an OMatG Linear-ODE backbone.

Per episode: pi_old <- theta. Then for each of `batches` mini-batches: sample `targets` training crystals,
roll out `group` SDE trajectories per crystal with pi_old (recording noise and means), score them with the hybrid
reward, compute group advantages, and run `epochs` PPO updates (one optimizer step each, gradients accumulated over
all steps and chunks). If the mean policy ratio leaves [1/rollback, rollback], the last step is undone and the
episode's remaining updates are skipped (our reading of the paper's "ratio rollback threshold").

Multi-GPU: launch with torchrun, one process per GPU. Each process draws targets/GPUs of every mini-batch's
crystals, rolls out and scores them, and gradients are summed over processes before each optimizer step, so an
update equals the single-GPU update on the full mini-batch. Advantages are normalized within each crystal's group,
which lives on one process, so nothing else is exchanged.
"""
import argparse
import copy
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crystalgrpo  # noqa: E402,F401  (sets output defaults before other imports)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

from crystalgrpo.backbone import (load_backbone, load_split, ode_sample, pick_device, sample_prior,  # noqa: E402
                                  time_grid, to_pymatgen)
from crystalgrpo.evaluate import evaluate  # noqa: E402
from crystalgrpo.grpo import GRPOConfig, group_advantages, step_terms, surrogate  # noqa: E402
from crystalgrpo.reward import MaceEnergy, Reward, RewardConfig  # noqa: E402
from crystalgrpo.sde import SDEConfig, sde_sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def setup_distributed() -> tuple[int, int]:
    """(rank, world size). Under torchrun: one process per GPU over NCCL; otherwise a single process."""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)  # from here on "cuda" means this process's GPU
    dist.init_process_group("nccl", timeout=timedelta(hours=1), device_id=torch.device("cuda", local))
    return dist.get_rank(), dist.get_world_size()


def all_sum(t: torch.Tensor, world: int) -> torch.Tensor:
    if world > 1:
        dist.all_reduce(t)
    return t


def forever(loader, size):
    """Endless mini-batches of exactly `size` crystals (the short last batch of each pass is skipped)."""
    while True:
        for b in loader:
            if len(b.n_atoms) == size:
                yield b


def rollout(old_net, spec, sde_cfg, targets, group, points, chunk, device):
    """group SDE rollouts per target with the behaviour policy. Returns recorded chunks and final structures."""
    reps = [d for d in targets.to_data_list() for _ in range(group)]  # target-major: index = i * group + g
    chunks, finals = [], []
    for i in range(0, len(reps), chunk):
        xb = Batch.from_data_list(reps[i:i + chunk]).to(device)
        x0 = sample_prior(spec, xb)
        final, steps = sde_sample(old_net, spec, sde_cfg, x0, points, record=True)
        chunks.append((x0, steps))
        finals += to_pymatgen(final)
    return chunks, finals


def ppo_pass(net, ref_net, spec, sde_cfg, grpo_cfg, chunks, adv, points, world):
    """One pass over the stored transitions. Accumulates gradients of -objective / N, where N counts the
    transitions on all processes, sums the gradients over processes, and returns diagnostics averaged over all
    transitions."""
    times = time_grid(points, adv.device)
    n_total = all_sum(torch.tensor(float(adv.numel() * (points - 1)), device=adv.device), world).item()
    stats = torch.zeros(4, dtype=torch.float64, device=adv.device)  # sums of ratio, clip fraction, kl, objective
    offset = 0
    for x0, steps in chunks:
        nb = len(x0.n_atoms)
        a = adv[offset:offset + nb]
        offset += nb
        for t, st in enumerate(steps):
            s, h = times[t], times[t + 1] - times[t]
            log_ratio, kl = step_terms(net, ref_net, spec, sde_cfg, grpo_cfg, x0, st, s, h)
            objective, ratio, clip_frac = surrogate(grpo_cfg, log_ratio, kl, a)
            (-objective.sum() / n_total).backward()
            stats += torch.stack([ratio.sum(), clip_frac.sum(), kl.detach().sum(), objective.detach().sum()]).double()
    if world > 1:
        grads = [prm.grad for prm in net.parameters() if prm.grad is not None]
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        for g, summed in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(summed)
        dist.all_reduce(stats)
    return dict(zip(("ratio", "clip", "kl", "objective"), (stats / n_total).tolist()))


def validate(net, spec, dataset, n, points, device, n_workers):
    targets, cands = [], []
    for batch in load_split(dataset, "val", 256, limit=n):
        batch = batch.to(device)
        cands += [[s] for s in to_pymatgen(ode_sample(net, spec, sample_prior(spec, batch), points))]
        targets += to_pymatgen(batch)
    summary, _ = evaluate(cands, targets, n_workers=n_workers)
    return summary["MR@1"], summary["RMSE@1"]


def check_in_sync(net, world):
    """All processes must hold identical weights (they apply identical updates); fail loudly if not."""
    if world == 1:
        return
    check = torch.stack([prm.detach().double().sum() for prm in net.parameters()]).sum().reshape(1)
    gathered = [torch.zeros_like(check) for _ in range(world)]
    dist.all_gather(gathered, check)
    if any(not torch.equal(g, gathered[0]) for g in gathered):
        raise RuntimeError(f"model weights differ between GPUs: {[g.item() for g in gathered]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mp_20")
    p.add_argument("--variant", choices=["Q", "C"], default="Q")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--batches", type=int, default=3, help="mini-batches per episode (paper: 3)")
    p.add_argument("--targets", type=int, default=256, help="training crystals per mini-batch, all GPUs (paper: 256)")
    p.add_argument("--group", type=int, default=12, help="rollouts per crystal G (paper: 12)")
    p.add_argument("--points", type=int, default=50, help="integration time points (paper: 50)")
    p.add_argument("--reward", choices=["hybrid", "energy"], default="hybrid",
                   help="hybrid = main Q/C results; energy = the paper's energy-only ablation")
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--drift", choices=["flowgrpo", "none"], default="flowgrpo")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=1, help="PPO updates per mini-batch (not given in the paper)")
    p.add_argument("--beta", type=float, default=0.04, help="KL weight (not given in the paper)")
    p.add_argument("--rollback", type=float, default=1.5, help="ratio rollback threshold (paper: 1.5)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--chunk", type=int, default=768, help="structures per forward pass (memory knob)")
    p.add_argument("--tf32", action="store_true",
                   help="TF32 tensor cores for float32 matmuls: faster on A100/H100, slightly less precise")
    p.add_argument("--limit", type=int, default=None, help="use only the first n training crystals (debugging)")
    p.add_argument("--val-every", type=int, default=0, help="ODE MR@1 on the first --val-n val crystals; 0 = off")
    p.add_argument("--val-n", type=int, default=256)
    p.add_argument("--save-every", type=int, default=50, help="resume checkpoint every n episodes")
    p.add_argument("--snapshot-every", type=int, default=50,
                   help="keep the policy every n episodes, to pick the best one by validation (0 = final only)")
    p.add_argument("--out", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rank, world = setup_distributed()
    lead = rank == 0
    if args.targets % world:
        raise SystemExit(f"--targets {args.targets} is not divisible by the number of GPUs ({world})")
    local_targets = args.targets // world

    out = Path(args.out or f"runs/{args.dataset}_{args.variant}_{args.reward}")
    if lead:
        out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed + 1000 * rank)  # different rollout noise and crystals on each GPU
    np.random.seed(args.seed + 1000 * rank)
    device = pick_device()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32

    net, spec = load_backbone(ROOT / "checkpoints/omatg" / args.dataset / "Linear-ODE", device)
    ref_net = copy.deepcopy(net).requires_grad_(False)
    old_net = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    start = 0
    ckpt = out / "ckpt_last.pt"
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["episode"]
    if lead:
        log_path = out / "log.jsonl"
        if log_path.exists():  # episodes after the checkpoint (all, on a fresh start) are rerun: drop their old lines
            rows = [r for r in log_path.read_text().splitlines() if r and json.loads(r)["episode"] <= start]
            log_path.write_text("".join(r + "\n" for r in rows))
        (out / "config.json").write_text(json.dumps(dict(vars(args), gpus=world), indent=1))

    sde_cfg = SDEConfig(noise_level=args.noise, drift=args.drift)
    grpo_cfg = GRPOConfig(variant=args.variant, beta=args.beta)
    gt = np.load(ROOT / "cache" / f"{args.dataset}_train_gt_energy.npy")
    cores = int(os.environ.get("SLURM_CPUS_ON_NODE", "1"))
    mace = MaceEnergy(ROOT / "checkpoints/mace/mace-mp-0-medium.model", device=device)
    reward = Reward(RewardConfig(mode=args.reward), mace, n_workers=max(1, cores // world))
    batches = forever(load_split(args.dataset, "train", local_targets, shuffle=True, limit=args.limit), local_targets)
    if lead:
        print(f"device {device} x{world} | {args.dataset} {args.variant} | episodes {start}..{args.episodes} | "
              f"{args.batches}x{args.targets}x{args.group} rollouts/episode ({local_targets} crystals per GPU), "
              f"{args.points} points{' | TF32' if args.tf32 else ''} | out {out}", flush=True)

    for episode in range(start, args.episodes):
        t_ep = time.time()
        old_net.load_state_dict(net.state_dict())
        prev_state, stopped = None, False
        log = dict(episode=episode + 1, reward=[], match=[], valid=[], ratio=[], clip=[], kl=[], grad=[],
                   t_rollout=0.0, t_reward=0.0, t_update=0.0)
        for _ in range(args.batches):
            targets = next(batches)
            t0 = time.time()
            chunks, finals = rollout(old_net, spec, sde_cfg, targets.clone().to(device), args.group, args.points,
                                     args.chunk, device)
            log["t_rollout"] += time.time() - t0
            t0 = time.time()
            groups = [finals[i * args.group:(i + 1) * args.group] for i in range(len(targets.n_atoms))]
            res = reward(groups, to_pymatgen(targets), gt[targets.idx.cpu().numpy()])
            adv = group_advantages(grpo_cfg, res["reward"], res["valid"], res["matched"])
            adv = torch.tensor(adv.reshape(-1), dtype=torch.float32, device=device)
            means = all_sum(torch.tensor([res["reward"].mean(), res["matched"].mean(), res["valid"].mean()],
                                         dtype=torch.float64, device=device), world) / world
            log["t_reward"] += time.time() - t0
            log["reward"].append(float(means[0]))
            log["match"].append(float(means[1]))
            log["valid"].append(float(means[2]))

            t0 = time.time()
            for _ in range(args.epochs):
                if stopped:
                    break
                opt.zero_grad(set_to_none=True)
                stats = ppo_pass(net, ref_net, spec, sde_cfg, grpo_cfg, chunks, adv, args.points, world)
                log["ratio"].append(stats["ratio"])
                log["clip"].append(stats["clip"])
                log["kl"].append(stats["kl"])
                if not (1.0 / args.rollback <= stats["ratio"] <= args.rollback):  # same value on every GPU
                    if prev_state is not None:
                        net.load_state_dict(prev_state)
                    opt.zero_grad(set_to_none=True)
                    stopped = True
                    break
                prev_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                log["grad"].append(float(torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)))
                opt.step()
            log["t_update"] += time.time() - t0

        last = episode + 1 == args.episodes
        save = (episode + 1) % args.save_every == 0 or last
        if save:
            check_in_sync(net, world)
        if not lead:
            continue

        row = {k: (float(np.mean(v)) if isinstance(v, list) and v else v) for k, v in log.items()}
        row.update(rolled_back=stopped, t_episode=time.time() - t_ep)
        if device == "cuda":
            row["gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9  # peak so far on GPU 0, for sizing --chunk
        if args.val_every and (episode + 1) % args.val_every == 0:
            row["val_MR@1"], row["val_RMSE@1"] = validate(net, spec, args.dataset, args.val_n, args.points, device,
                                                         max(1, cores // world))
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        val = f" | val MR@1 {row['val_MR@1']:.1f}" if "val_MR@1" in row else ""
        val = (f" | GPU {row['gpu_gb']:.1f} GB" if "gpu_gb" in row else "") + val
        print(f"ep {episode + 1:5d} | reward {row['reward']:.4f} match {100 * row['match']:5.1f}% "
              f"valid {100 * row['valid']:5.1f}% | ratio {row['ratio']:.4f} clip {row['clip']:.3f} "
              f"kl {row['kl']:.2e} grad {row['grad'] if row['grad'] != [] else float('nan'):.3f}"
              f"{' ROLLBACK' if stopped else ''} | {row['t_episode']:.0f}s "
              f"(roll {row['t_rollout']:.0f} rew {row['t_reward']:.0f} upd {row['t_update']:.0f}){val}", flush=True)

        if save:
            tmp = ckpt.with_suffix(".tmp")  # write then rename, so a job killed mid-save keeps the previous checkpoint
            torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), episode=episode + 1,
                            config=vars(args)), tmp)
            tmp.replace(ckpt)
        if (args.snapshot_every and (episode + 1) % args.snapshot_every == 0) or last:
            torch.save(dict(model=net.state_dict(), episode=episode + 1), out / f"policy_ep{episode + 1}.pt")
    reward.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
