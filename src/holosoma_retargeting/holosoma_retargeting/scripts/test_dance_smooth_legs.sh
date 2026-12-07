#!/usr/bin/env bash
set -euo pipefail
DANCE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DANCE_SCRIPT_DIR/.."
source "$DANCE_SCRIPT_DIR/dance_motion_common.sh"
DANCE_REQUEST="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
DANCE_FRAMES=full
if [[ $# -gt 0 && "$1" != --* ]]; then DANCE_FRAMES="$1"; shift; fi
resolve_dance_motion "$DANCE_REQUEST" "$DANCE_FRAMES"
exec python examples/robot_retarget_dance_npz.py \
  --input-motion "$DANCE_INPUT" --task-name "$DANCE_TASK" \
  --save-dir "$DANCE_OUTPUT" --frame-limit "$DANCE_LIMIT" \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.001 \
  --retargeter.balance.ik-swing-weight 300 \
  --retargeter.balance.max-iterations 10 \
  --forward-center.center-weight 0 \
  --forward-center.preferred-max-shift 0.60 \
  --smooth-leg.lead-frames 10 "$@"
