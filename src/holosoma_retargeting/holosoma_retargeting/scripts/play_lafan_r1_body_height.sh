#!/usr/bin/env bash
set -euo pipefail
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_DIR/.."
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_MOTION=dance1_subject1
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_FRAMES=500
if [[ $# -gt 0 && "$1" != --* ]]; then OMNI_HEIGHT_10MM_MULTISEED_PLAYER_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then OMNI_HEIGHT_10MM_MULTISEED_PLAYER_FRAMES="$1"; shift; fi
if [[ ! "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a LAFAN motion name and a positive frame count.' >&2
  exit 2
fi
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_TASK="${OMNI_HEIGHT_10MM_MULTISEED_PLAYER_MOTION}_r1_10mm_multiseed_f0_n${OMNI_HEIGHT_10MM_MULTISEED_PLAYER_FRAMES}"
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_OUTPUT="demo_results/r1/lafan_robot_points_initial/$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_TASK"
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_RESULT="$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_OUTPUT/$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_TASK.npz"
OMNI_HEIGHT_10MM_MULTISEED_PLAYER_BASELINE="$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_OUTPUT/${OMNI_HEIGHT_10MM_MULTISEED_PLAYER_TASK}_before_balance.npz"
if [[ ! -f "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_RESULT" || ! -f "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_BASELINE" ]]; then
  echo "Missing result or nominal checkpoint. Run: bash scripts/test_lafan_r1_body_height.sh $OMNI_HEIGHT_10MM_MULTISEED_PLAYER_MOTION $OMNI_HEIGHT_10MM_MULTISEED_PLAYER_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_RESULT" \
  --original-qpos-npz "$OMNI_HEIGHT_10MM_MULTISEED_PLAYER_BASELINE" --no-assume-object-in-qpos \
  --robot-urdf models/r1/r1_26dof_balance.urdf --robot-xml models/r1/r1_26dof_balance.xml \
  --loop --show-motion-annotations --show-foot-placements --support-contact-mode recorded "$@"
