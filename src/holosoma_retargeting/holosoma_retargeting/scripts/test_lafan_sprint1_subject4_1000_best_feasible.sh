#!/usr/bin/env bash
# First 1000 frames; wider planning limits, softer swing target, unchanged stance anchor.
set -euo pipefail
SPRINT_BEST_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SPRINT_BEST_SCRIPT_DIR/test_lafan_sprint1_subject4.sh" --frames 1000 "$@" \
  --save-dir demo_results/g1/lafan_socp_best_feasible/sprint1_subject4_f0_n1000 \
  --retargeter.balance.max-step-adjustment 0.20 \
  --retargeter.balance.max-swing-speed 3.0 \
  --retargeter.balance.ik-swing-weight 300.0 \
  --retargeter.foot-sticking-tolerance 0.03
