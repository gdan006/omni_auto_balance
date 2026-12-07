#!/usr/bin/env bash
# Separate foot SOCP before Omni IK; retain the original joint runner settings.
set -euo pipefail
SOCP_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SOCP_SCRIPT_DIR/.."
SOCP_MOTION="${1:-dance2_subject1}"
exec python examples/robot_retarget_socp_leg10.py \
  --task-type robot_only --robot g1 --data-format lafan \
  --data-path demo_data/lafan --task-name "$SOCP_MOTION" \
  --save-dir "demo_results/g1/lafan_socp_padding10cm/$SOCP_MOTION" \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.02 \
  --retargeter.balance.preview-source human \
  --retargeter.balance.xcom-support-padding 0.10 \
  --retargeter.balance.max-iterations 10 \
  --retargeter.balance.leg-stance-shift-ratio 0.15
