#!/usr/bin/env bash
set -eo pipefail
DANCE_CURRENT_20K_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CONDA_ENV_NAME=hsmujoco
exec bash "$DANCE_CURRENT_20K_DIR/test_mujoco_trained_dance.sh" current_pipeline \
  --checkpoint "$DANCE_CURRENT_20K_DIR/../src/holosoma/holosoma/current_pipeline/model_19999 (1).pt" "$@"
