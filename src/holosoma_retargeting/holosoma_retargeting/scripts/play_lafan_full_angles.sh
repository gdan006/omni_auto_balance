#!/usr/bin/env bash
set -euo pipefail
FULL_ANGLES_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$FULL_ANGLES_PLAYER_DIR/.."
FULL_ANGLES_PLAYER_MOTION=dance2_subject1
FULL_ANGLES_PLAYER_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then FULL_ANGLES_PLAYER_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then FULL_ANGLES_PLAYER_FRAMES="$1"; shift; fi
if [[ ! "$FULL_ANGLES_PLAYER_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$FULL_ANGLES_PLAYER_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a LAFAN motion name and a positive frame count.' >&2
  exit 2
fi
FULL_ANGLES_PLAYER_TASK="${FULL_ANGLES_PLAYER_MOTION}_full_angles_f0_n${FULL_ANGLES_PLAYER_FRAMES}"
FULL_ANGLES_PLAYER_OUTPUT="demo_results/g1/lafan_full_angles/$FULL_ANGLES_PLAYER_TASK"
FULL_ANGLES_PLAYER_RESULT="$FULL_ANGLES_PLAYER_OUTPUT/$FULL_ANGLES_PLAYER_TASK.npz"
FULL_ANGLES_PLAYER_BASELINE="$FULL_ANGLES_PLAYER_OUTPUT/${FULL_ANGLES_PLAYER_TASK}_before_balance.npz"
if [[ ! -f "$FULL_ANGLES_PLAYER_RESULT" || ! -f "$FULL_ANGLES_PLAYER_BASELINE" ]]; then
  echo "Missing result or nominal checkpoint. Run: bash scripts/test_lafan_full_angles.sh $FULL_ANGLES_PLAYER_MOTION $FULL_ANGLES_PLAYER_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$FULL_ANGLES_PLAYER_RESULT" \
  --original-qpos-npz "$FULL_ANGLES_PLAYER_BASELINE" --no-assume-object-in-qpos \
  --loop --show-motion-annotations --show-foot-placements "$@"
