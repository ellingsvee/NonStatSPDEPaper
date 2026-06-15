#!/usr/bin/env bash
# Local equivalent of submit_sweep.sh: runs all tasks for an experiment
# sequentially (or with limited parallelism) on this machine, then merges
# and plots. No Slurm required.
#
# Usage:
#   bash examples/simulation_study/slurm/run_local.sh [experiment]
#
# Env overrides:
#   EXPERIMENT    experiment name (default: sweep_n_obs)
#   OUTPUT_ROOT   shard/log root (default: examples/simulation_study/output/local)
#   MAX_PARALLEL  number of tasks to run concurrently (default: 1)
#   TASK_IDS      whitespace-separated list of task ids to run (default: all)
# set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

EXPERIMENT="${1:-${EXPERIMENT:-sweep_n_obs}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-examples/simulation_study/output/local}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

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

if [[ -n "${TASK_IDS:-}" ]]; then
  read -r -a IDS <<<"${TASK_IDS}"
else
  IDS=()
  for ((i = 0; i < N_TASKS; i++)); do IDS+=("$i"); done
fi

echo "Running ${EXPERIMENT}: ${#IDS[@]} task(s) with up to ${MAX_PARALLEL} in parallel"
echo "Manifest: ${OUTPUT_ROOT}/${EXPERIMENT}/manifest.csv"
echo "Logs:     ${OUTPUT_ROOT}/logs/"

run_task() {
  local task_id="$1"
  local log="${OUTPUT_ROOT}/logs/${EXPERIMENT}_task_${task_id}.log"
  echo "[task ${task_id}] start (log: ${log})"
  if uv run python -m examples.simulation_study.cluster \
    --experiment "${EXPERIMENT}" \
    --output-root "${OUTPUT_ROOT}" \
    run-task \
    --task-id "${task_id}" \
    --overwrite \
    >"${log}" 2>&1; then
    echo "[task ${task_id}] ok"
  else
    local rc=$?
    echo "[task ${task_id}] FAILED (exit ${rc}); see ${log}" >&2
    return "${rc}"
  fi
}

FAILED=0
if [[ "${MAX_PARALLEL}" -le 1 ]]; then
  for tid in "${IDS[@]}"; do
    run_task "${tid}" || FAILED=$((FAILED + 1))
  done
else
  pids=()
  for tid in "${IDS[@]}"; do
    while (($(jobs -rp | wc -l) >= MAX_PARALLEL)); do
      wait -n || FAILED=$((FAILED + 1))
    done
    run_task "${tid}" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "${pid}" || FAILED=$((FAILED + 1))
  done
fi

if ((FAILED > 0)); then
  echo "${FAILED} task(s) failed; skipping merge." >&2
  exit 1
fi

echo "All tasks done; merging and plotting..."
uv run python -m examples.simulation_study.cluster \
  --experiment "${EXPERIMENT}" \
  --output-root "${OUTPUT_ROOT}" \
  merge

echo "Done."
