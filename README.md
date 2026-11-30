# CrystalGRPO replication (unofficial)

An independent re-implementation of CrystalGRPO, "Target-Aligned and Coverage-Preserving Reinforcement Learning for
Flow-Based Crystal Structure Prediction" (arXiv:2608.06582), built on the OMatG flow-matching backbone. The original
authors have not released their code; this is not their implementation.

## Contents
- `crystalgrpo/backbone.py`: loads the pretrained OMatG model and the MP-20 / MPTS-52 splits
- `crystalgrpo/sde.py`: the stochastic (SDE) form of the flow used for RL rollouts
- `crystalgrpo/grpo.py`: group-relative advantages and the policy-gradient update
- `crystalgrpo/reward.py`: reward from MACE energy and StructureMatcher recovery
- `crystalgrpo/evaluate.py`: match rate and RMSE
- `scripts/precompute_gt_energy.py`: MACE energies of the reference structures, used by the reward
- `scripts/train.py`: RL post-training
- `scripts/eval_sampler.py`: sampling and evaluation of a checkpoint
- `scripts/check_*.py`: quick checks of each part

## Requirements
- Python 3.12 and torch 2.8 (`constraints.txt`), torch-geometric, torch-scatter, pymatgen, smact, mace-torch, pyyaml
- OMatG installed from its repository (provides the `omg` package), with its pretrained MP-20 / MPTS-52 checkpoints
- The MACE-MP-0 medium checkpoint

## Usage
    python scripts/precompute_gt_energy.py --help
    python scripts/train.py --help
    python scripts/eval_sampler.py --help

## Results from our runs (MP-20)
| | MR@1 | MR@20 | RMSE |
|---|---|---|---|
| OMatG base (our reproduction) | 64.4 | | |
| CrystalGRPO-Q, ours / paper | 65.56 / 64.32 | 76.41 / 76.46 | 0.0486 / 0.0722 |
| CrystalGRPO-C, ours / paper | | 75.65 / 77.72 | |

CrystalGRPO-Q reproduces. CrystalGRPO-C does not; the paper does not give its KL weight. OMatG base on MPTS-52 (our
reproduction): MR@1 25.0.
