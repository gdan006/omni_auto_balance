#!/usr/bin/env bash
set -euo pipefail
DOREMON_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DOREMON_SCRIPT_DIR/.."
# Full 3840-frame R1 source at 50 Hz -> G1, using the existing smooth-leg method.
exec python examples/robot_retarget_dance_npz.py \
  --task-name doremon \
  --save-dir demo_results/g1/dance_smooth_legs/doremon \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.001 \
  --retargeter.balance.ik-swing-weight 300 \
  --retargeter.balance.max-iterations 10 \
  --forward-center.center-weight 0 \
  --forward-center.preferred-max-shift 0.60 \
  --smooth-leg.lead-frames 10 "$@"
