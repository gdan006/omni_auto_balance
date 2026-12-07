#!/usr/bin/env bash
# Separate double-support 5 cm foot-planning variant; no inset constraint in final IK. G1, source SMPL-X -> nominal Omni -> current 10 mm multiseed balance.
set -eo pipefail
FLIP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLIP_RT="$FLIP_ROOT/src/holosoma_retargeting/holosoma_retargeting"
FLIP_SOURCE="$FLIP_ROOT/chunwan-flip/raw_npz_before_retargeting/90_08_stageii.npz"
FLIP_PROCESSED="$FLIP_RT/demo_data/chunwan_smplx/90_08_stageii.npz"
FLIP_MODEL="${SMPLX_NEUTRAL_MODEL:-}"
if [[ "${1:-}" == --smplx-model ]]; then
  FLIP_MODEL="${2:?Expected path to SMPLX_NEUTRAL.npz}"
  shift 2
fi
if [[ ! -f "$FLIP_PROCESSED" ]]; then
  if [[ -z "$FLIP_MODEL" || ! -f "$FLIP_MODEL" ]]; then
    echo 'Source needs SMPL-X FK conversion. Supply --smplx-model /absolute/path/SMPLX_NEUTRAL.npz' >&2
    exit 2
  fi
  python "$FLIP_RT/data_utils/prep_single_smplx.py" --input "$FLIP_SOURCE" \
    --model "$FLIP_MODEL" --output "$FLIP_PROCESSED" --fps 30
fi
cd "$FLIP_RT"
exec python examples/robot_retarget_com_inset.py \
  --task-type robot_only --robot g1 --data-format smplx \
  --data-path demo_data/chunwan_smplx --task-name 90_08_stageii \
  --save-dir demo_results/g1/chunwan_balance_com_inset_5cm/90_08_stageii \
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001 \
  --com-inset.margin 0.05 \
  --retargeter.balance.fps 30 \
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10 \
  --double-support.max-attempts 10 --forward-center.center-weight 0 \
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback \
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10 "$@"
