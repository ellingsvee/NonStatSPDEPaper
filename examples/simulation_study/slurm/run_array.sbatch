#!/usr/bin/env bash
#SBATCH --job-name=sim-study
#SBATCH --output=examples/simulation_study/output/slurm/logs/%x_%A_%a.out
#SBATCH --error=examples/simulation_study/output/slurm/logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set; this script must be run as a job array}"

module purge
module load Mamba/23.11.0-0
module load CUDA/12.9.1
module load Rust/1.91.1-GCCcore-14.2.0

echo "Running job on $(hostname) at $(date)"
nvidia-smi
export PYTHONUNBUFFERED=1

RUN_TASK_ARGS=()
if [[ -n "${TASK_REP_START:-}" ]]; then
  RUN_TASK_ARGS+=(--rep-start "${TASK_REP_START}")
fi
if [[ -n "${TASK_REP_LIMIT:-}" ]]; then
  RUN_TASK_ARGS+=(--max-reps "${TASK_REP_LIMIT}")
fi

/usr/bin/time -v mamba run -n fracnonstatspde python -m examples.simulation_study.cluster \
  --experiment "${EXPERIMENT}" \
  --output-root "${OUTPUT_ROOT}" \
  run-task \
  --task-id "${TASK_ID}" \
  --overwrite \
  "${RUN_TASK_ARGS[@]}"
