#!/usr/bin/env bash
# Evaluate only Omni 20k; reuse existing current-pipeline 50-run results.
set -eo pipefail
OMNI_20K_EVAL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$OMNI_20K_EVAL_ROOT"
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
exec env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/evaluate_omni_against_cached_current.py "$@"
