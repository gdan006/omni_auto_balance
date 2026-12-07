#!/usr/bin/env bash
# Full human LAFAN motion, opt-in joint IK+foot SOCP, separate output directory.
set -euo pipefail
JOINT_SOCP_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$JOINT_SOCP_SCRIPT_DIR/.."
JOINT_SOCP_MOTION="${1:-dance2_subject1}"
if [[ ! -f "demo_data/lafan/$JOINT_SOCP_MOTION.npy" ]]; then
  echo "Missing LAFAN input: demo_data/lafan/$JOINT_SOCP_MOTION.npy" >&2
  exit 1
fi
exec python examples/robot_retarget_joint_socp.py \
  --task-type robot_only --robot g1 --data-format lafan \
  --data-path demo_data/lafan --task-name "$JOINT_SOCP_MOTION" \
  --save-dir "demo_results/g1/lafan_joint_socp/$JOINT_SOCP_MOTION" \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.02 \
  --retargeter.balance.max-iterations 10
