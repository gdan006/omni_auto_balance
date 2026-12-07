#!/usr/bin/env bash
set -eo pipefail
DANCE_20000_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CONDA_ENV_NAME=hsmujoco
exec bash "$DANCE_20000_SCRIPT_DIR/test_mujoco_trained_dance.sh" omni \
  --checkpoint "$DANCE_20000_SCRIPT_DIR/../src/holosoma/holosoma/omni/model_19999.pt" "$@"
