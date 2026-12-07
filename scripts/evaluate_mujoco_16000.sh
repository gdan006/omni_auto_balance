#!/usr/bin/env bash
# Quantitative evaluation of both policies; produces reward and tracking charts.
set -eo pipefail
DANCE_EVAL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DANCE_EVAL_ROOT"
source scripts/source_mujoco_setup.sh
exec env CUDA_VISIBLE_DEVICES='' python scripts/evaluate_dance_mujoco.py "$@"
