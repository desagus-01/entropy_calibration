#!/bin/bash
#SBATCH --job-name=entropy_cpu_gpu
#SBATCH --partition=yss,jsteinhardt,binyu
#SBATCH --gpus=A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=entropy_cpu_gpu-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Use the SCF Python environment; do not mix in a local virtualenv.
# If necessary select the SCF Python module before submitting (module avail).
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# Prevent an inherited CPU-only JAX platform selection.
unset JAX_PLATFORMS JAX_PLATFORM_NAME

python -u benchmark_cpu_gpu.py \
    --data "${1:-../data/sp500_returns.parquet}" \
    --output "cpu_gpu_${SLURM_JOB_ID}"
