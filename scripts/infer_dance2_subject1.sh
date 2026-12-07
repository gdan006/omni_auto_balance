#!/usr/bin/env bash
# Original ONNX inference for the six dance2_subject1 policies.
set -eo pipefail
DANCE2_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DANCE2_ROOT"
if [[ $# -lt 2 ]]; then
  echo 'Usage: bash scripts/infer_dance2_subject1.sh omni|balance 20|24|30 [policy options]' >&2
  exit 2
fi
case "$1" in
  omni) DANCE2_RUN=20261201_100406-dance2_subject1_before_balance-locomotion ;;
  balance) DANCE2_RUN=20261202_145652-dance2_subject1_after_balance-locomotion ;;
  *) echo 'Expected omni or balance' >&2; exit 2 ;;
esac
case "$2" in
  20|20k|20000) DANCE2_ITER=20000 ;;
  24|24k|24000) DANCE2_ITER=24000 ;;
  30|30k|30000|29999) DANCE2_ITER=29999 ;;
  *) echo 'Expected iteration 20, 24 or 30 (thousand)' >&2; exit 2 ;;
esac
shift 2
DANCE2_MODEL="$DANCE2_ROOT/WholeBodyTracking/$DANCE2_RUN/model_$DANCE2_ITER.onnx"
[[ -f "$DANCE2_MODEL" ]] || { echo "Missing model: $DANCE2_MODEL" >&2; exit 1; }
if [[ "${1:-}" == --check-only ]]; then
  echo "$DANCE2_MODEL"
  exit 0
fi
export CONDA_ENV_NAME=hsinference
source scripts/source_inference_setup.sh
exec python src/holosoma_inference/holosoma_inference/run_policy.py \
  inference:g1-29dof-wbt \
  --task.model-path "$DANCE2_MODEL" \
  --task.no-use-joystick --task.use-sim-time --task.rl-rate 50 --task.interface lo \
  "$@"
