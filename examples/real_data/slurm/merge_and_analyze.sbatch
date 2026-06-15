#!/usr/bin/env bash
#SBATCH --job-name=real-merge
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

SPEC="${SPEC:?SPEC not set}"

module purge
module load Mamba/23.11.0-0
module load Rust/1.91.1-GCCcore-14.2.0

echo "Merging and analyzing real-data outputs for ${SPEC} on $(hostname) at $(date)"
export PYTHONUNBUFFERED=1
export JAX_PLATFORM_NAME=cpu

/usr/bin/time -v mamba run -n fracnonstatspde python -m examples.real_data.cluster \
  --spec "${SPEC}" analyze
