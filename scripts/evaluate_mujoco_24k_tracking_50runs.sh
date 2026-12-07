#!/usr/bin/env bash
set -eo pipefail
TRACKING_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TRACKING_ROOT"
exec bash scripts/evaluate_mujoco_omni24k_balance24k_50runs.sh \
  --output-dir "$TRACKING_ROOT/eval_results/dance1_subject1_mujoco_24k_tracking_50runs" \
  "$@"
