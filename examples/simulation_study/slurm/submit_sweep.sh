#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

EXPERIMENT="${1:-${EXPERIMENT:-sweep_n_obs}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-examples/simulation_study/output/slurm}"
MAX_RUNNING="${MAX_RUNNING:-4}"

cd "${REPO_ROOT}"
mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/${EXPERIMENT}/tasks"

N_TASKS="$(
  uv run python -m examples.simulation_study.cluster \
    --experiment "${EXPERIMENT}" \
    --output-root "${OUTPUT_ROOT}" \
    count
)"

if [[ "${N_TASKS}" -lt 1 ]]; then
  echo "No tasks for experiment ${EXPERIMENT}" >&2
  exit 1
fi

uv run python -m examples.simulation_study.cluster \
  --experiment "${EXPERIMENT}" \
  --output-root "${OUTPUT_ROOT}" \
  manifest

ARRAY_JOB="$(
  sbatch --parsable \
    --array="0-$((N_TASKS - 1))%${MAX_RUNNING}" \
    --output="${OUTPUT_ROOT}/logs/%x_%A_%a.out" \
    --error="${OUTPUT_ROOT}/logs/%x_%A_%a.err" \
    --export=ALL,EXPERIMENT="${EXPERIMENT}",OUTPUT_ROOT="${OUTPUT_ROOT}" \
    "${SCRIPT_DIR}/run_array.sbatch"
)"

MERGE_JOB="$(
  sbatch --parsable \
    --dependency="afterok:${ARRAY_JOB}" \
    --output="${OUTPUT_ROOT}/logs/%x_%j.out" \
    --error="${OUTPUT_ROOT}/logs/%x_%j.err" \
    --export=ALL,EXPERIMENT="${EXPERIMENT}",OUTPUT_ROOT="${OUTPUT_ROOT}" \
    "${SCRIPT_DIR}/merge_and_plot.sbatch"
)"

echo "Submitted ${EXPERIMENT}: array job ${ARRAY_JOB}, merge/plot job ${MERGE_JOB}"
echo "Array tasks: ${N_TASKS}; max running at once: ${MAX_RUNNING}"
echo "Manifest: ${OUTPUT_ROOT}/${EXPERIMENT}/manifest.csv"
