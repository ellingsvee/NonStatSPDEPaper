#!/usr/bin/env bash
# Run a single experiment locally, sequentially, with per-rep checkpointing.
#
# Usage:
#   bash examples/simulation_study/run_local.sh <experiment_name> [extra args...]
#
# Designed to be launched in its own tmux session per experiment. Results are
# appended to <output_dir>/<experiment>.csv after every rep, so an interrupted
# run keeps everything that already finished. Re-run the same command to resume.
# Pass --fresh to start over, --no-plot to skip plotting.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment_name> [--fresh] [--no-plot]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Steer JAX onto CUDA before any import so sparsejax auto-resolves to cudss_ffi.
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"

uv run python -m examples.simulation_study.run_local "$@"
