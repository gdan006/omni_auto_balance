#!/usr/bin/env bash
set -eo pipefail
DANCE_TRIALS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DANCE_TRIALS_ROOT"
source scripts/source_mujoco_setup.sh
exec env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/evaluate_dance_trials.py "$@"
