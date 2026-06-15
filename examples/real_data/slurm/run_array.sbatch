#!/usr/bin/env bash
#SBATCH --job-name=real-task
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set; submit as a job array}"
SPEC="${SPEC:?SPEC not set}"
KIND="${KIND:?KIND not set (full|cv)}"

module purge
module load Mamba/23.11.0-0
module load CUDA/12.9.1
module load Rust/1.91.1-GCCcore-14.2.0

echo "Running ${KIND} task ${TASK_ID} for spec ${SPEC} on $(hostname) at $(date)"
nvidia-smi
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

/usr/bin/time -v mamba run -n fracnonstatspde python -m examples.real_data.cluster \
  --spec "${SPEC}" \
  run-task --kind "${KIND}" --task-id "${TASK_ID}"
