#!/usr/bin/env bash
# Evaluate dance1_subject1, both 24k checkpoints, paired seeds 1 through 50.
set -eo pipefail
PAIR24_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PAIR24_ROOT"
export HOLOSOMA_PAIR_OMNI_CHECKPOINT="$PAIR24_ROOT/src/holosoma/holosoma/omni/model_23999.pt"
export HOLOSOMA_PAIR_BALANCE_CHECKPOINT="$PAIR24_ROOT/src/holosoma/holosoma/current_pipeline/model_23998.pt"
export HOLOSOMA_PAIR_BALANCE_LABEL='Omni + balance 24k'
exec bash scripts/evaluate_newrepo_pair_10runs.sh \
  --trials 50 \
  --output-dir "$PAIR24_ROOT/eval_results/dance1_subject1_mujoco_full_timeout_omni24k_balance24k_50runs" \
  "$@"
