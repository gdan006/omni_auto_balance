#!/usr/bin/env bash
# No training or retargeting: evaluate each existing checkpoint five times.
set -eo pipefail
BALANCE_EVAL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BALANCE_EVAL_ROOT"
exec bash scripts/evaluate_mujoco_16000_10runs.sh \
  --trials 5 --workers 2 --hardware --stability \
  --output-dir eval_results/dance1_subject1_16000_balance_5runs "$@"
