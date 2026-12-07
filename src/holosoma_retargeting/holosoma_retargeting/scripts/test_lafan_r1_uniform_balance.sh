#!/usr/bin/env bash
set -eo pipefail
R1_UNIFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R1_UNIFORM_DIR"
R1_UNIFORM_MOTION="${1:-dance1_subject1}"
R1_UNIFORM_FRAMES="${2:-500}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
exec python examples/robot_retarget_r1_uniform_balance.py \
  --task-name "$R1_UNIFORM_MOTION" --frames "$R1_UNIFORM_FRAMES" \
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001 \
  --retargeter.smooth-weight 0.8 \
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10 \
  --double-support.max-attempts 10 --forward-center.center-weight 0 \
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback \
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10 "$@"
