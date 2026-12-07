#!/usr/bin/env bash
# Both policies, 10 trials each; new output directory preserves earlier evaluation results.
set -eo pipefail
DANCE_HARDWARE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$DANCE_HARDWARE_ROOT/scripts/evaluate_mujoco_16000_10runs.sh" \
  --hardware --workers 2 \
  --output-dir "$DANCE_HARDWARE_ROOT/eval_results/dance1_subject1_16000_hardware_10runs" "$@"
