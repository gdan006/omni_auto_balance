#!/usr/bin/env bash
set -eo pipefail
DANCE_TEST_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$DANCE_TEST_SCRIPT_DIR/test_mujoco_trained_dance.sh" current_pipeline \
  --checkpoint "$DANCE_TEST_SCRIPT_DIR/../src/holosoma/holosoma/current_pipeline/model_12000 (4).pt" "$@"
