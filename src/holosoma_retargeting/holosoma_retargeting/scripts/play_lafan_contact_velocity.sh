#!/usr/bin/env bash
set -euo pipefail
CONTACT_VELOCITY_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$CONTACT_VELOCITY_PLAYER_DIR/.."
CONTACT_VELOCITY_PLAYER_MOTION=dance2_subject1
CONTACT_VELOCITY_PLAYER_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then CONTACT_VELOCITY_PLAYER_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then CONTACT_VELOCITY_PLAYER_FRAMES="$1"; shift; fi
if [[ ! "$CONTACT_VELOCITY_PLAYER_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$CONTACT_VELOCITY_PLAYER_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a LAFAN motion name and a positive frame count.' >&2
  exit 2
fi
CONTACT_VELOCITY_PLAYER_TASK="${CONTACT_VELOCITY_PLAYER_MOTION}_contact_velocity_f0_n${CONTACT_VELOCITY_PLAYER_FRAMES}"
CONTACT_VELOCITY_PLAYER_OUTPUT="demo_results/g1/lafan_contact_velocity/$CONTACT_VELOCITY_PLAYER_TASK"
CONTACT_VELOCITY_PLAYER_RESULT="$CONTACT_VELOCITY_PLAYER_OUTPUT/$CONTACT_VELOCITY_PLAYER_TASK.npz"
CONTACT_VELOCITY_PLAYER_BASELINE="$CONTACT_VELOCITY_PLAYER_OUTPUT/${CONTACT_VELOCITY_PLAYER_TASK}_before_balance.npz"
if [[ ! -f "$CONTACT_VELOCITY_PLAYER_RESULT" || ! -f "$CONTACT_VELOCITY_PLAYER_BASELINE" ]]; then
  echo "Missing result or nominal checkpoint. Run: bash scripts/test_lafan_contact_velocity.sh $CONTACT_VELOCITY_PLAYER_MOTION $CONTACT_VELOCITY_PLAYER_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$CONTACT_VELOCITY_PLAYER_RESULT" \
  --original-qpos-npz "$CONTACT_VELOCITY_PLAYER_BASELINE" --no-assume-object-in-qpos \
  --loop --show-motion-annotations --show-foot-placements "$@"
