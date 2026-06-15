#!/usr/bin/env bash
#SBATCH --job-name=sim-merge
#SBATCH --output=examples/simulation_study/output/slurm/logs/%x_%j.out
#SBATCH --error=examples/simulation_study/output/slurm/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Cluster-specific setup belongs here, for example:
# module purge
# module load Python

EXPERIMENT="${EXPERIMENT:-sweep_n_obs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-examples/simulation_study/output/slurm}"

uv run python -m examples.simulation_study.cluster \
  --experiment "${EXPERIMENT}" \
  --output-root "${OUTPUT_ROOT}" \
  merge
