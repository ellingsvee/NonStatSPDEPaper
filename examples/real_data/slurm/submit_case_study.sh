#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

SPEC="${1:-${SPEC:-precip}}"
MODE="${2:-${MODE:-all}}"
MAX_RUNNING="${MAX_RUNNING:-4}"

cd "${REPO_ROOT}"

OUTPUT_ROOT="$(
  SPEC_VALUE="${SPEC}" uv run python - <<'PY'
import os
from examples.real_data.specs import load_spec

print(load_spec(os.environ["SPEC_VALUE"]).output_root)
PY
)"
RUN_ROOT="${OUTPUT_ROOT}/${SPEC}"
mkdir -p "${RUN_ROOT}/logs"

submit_array() {
  local kind="$1"
  local n_tasks
  n_tasks="$(uv run python -m examples.real_data.cluster --spec "${SPEC}" \
    count --kind "${kind}")"
  if [[ "${n_tasks}" -lt 1 ]]; then
    echo "No ${kind} tasks for ${SPEC}" >&2
    return 1
  fi
  uv run python -m examples.real_data.cluster --spec "${SPEC}" \
    manifest --kind "${kind}" --out "${RUN_ROOT}/manifest_${kind}.csv" \
    >/dev/null
  sbatch --parsable \
    --job-name="real-${kind}" \
    --array="0-$((n_tasks - 1))%${MAX_RUNNING}" \
    --output="${RUN_ROOT}/logs/%x_%A_%a.out" \
    --error="${RUN_ROOT}/logs/%x_%A_%a.err" \
    --export="ALL,SPEC=${SPEC},KIND=${kind}" \
    "${SCRIPT_DIR}/run_array.sbatch"
}

submit_merge() {
  local depends="${1-}"
  local args=(
    --parsable
    --output="${RUN_ROOT}/logs/%x_%j.out"
    --error="${RUN_ROOT}/logs/%x_%j.err"
    --export="ALL,SPEC=${SPEC}"
  )
  if [[ -n "${depends}" ]]; then
    args+=(--dependency="${depends}")
  fi
  sbatch "${args[@]}" "${SCRIPT_DIR}/merge_and_analyze.sbatch"
}

case "${MODE}" in
full)
  JOB="$(submit_array full)"
  echo "Submitted full array: ${JOB}"
  ;;
cv)
  JOB="$(submit_array cv)"
  echo "Submitted cv array: ${JOB}"
  ;;
analyze)
  JOB="$(submit_merge "")"
  echo "Submitted merge/analyze: ${JOB}"
  ;;
all)
  FULL="$(submit_array full)"
  CV="$(submit_array cv)"
  MERGE="$(submit_merge "afterany:${FULL}:${CV}")"
  echo "Submitted ${SPEC}: full=${FULL} cv=${CV} merge=${MERGE}"
  echo "Max array concurrency: ${MAX_RUNNING}"
  echo "Manifests: ${RUN_ROOT}/manifest_full.csv, ${RUN_ROOT}/manifest_cv.csv"
  ;;
*)
  echo "Unknown MODE ${MODE} (expected: all|full|cv|analyze)" >&2
  exit 1
  ;;
esac
