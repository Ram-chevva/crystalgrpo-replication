import os

# Keep script output clean: OMatG's dataset loader prints a tqdm bar on every load.
os.environ.setdefault("TQDM_DISABLE", "1")

# On nodes without an NVIDIA driver, hide CUDA entirely so that torch's GPU probes (e.g. inside optimizer.step)
# return "no GPU" without printing "Can't initialize NVML". Must run before torch is imported.
if not os.path.exists("/dev/nvidiactl"):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Use exactly the cores Slurm allocated (nproc reports the whole node). Must run before torch is imported.
_cpus = os.environ.get("SLURM_CPUS_ON_NODE")
if _cpus:
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, _cpus)
