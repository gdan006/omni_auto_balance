#!/usr/bin/env bash
set -euo pipefail
DANCE_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DANCE_PLAYER_DIR/.."
source "$DANCE_PLAYER_DIR/dance_motion_common.sh"
DANCE_REQUEST="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
DANCE_FRAMES=full
if [[ $# -gt 0 && "$1" != --* ]]; then DANCE_FRAMES="$1"; shift; fi
resolve_dance_motion "$DANCE_REQUEST" "$DANCE_FRAMES"
DANCE_RESULT="$DANCE_OUTPUT/$DANCE_TASK.npz"
DANCE_BASELINE="$DANCE_OUTPUT/${DANCE_TASK}_before_balance.npz"
if [[ ! -f "$DANCE_RESULT" || ! -f "$DANCE_BASELINE" ]]; then
  echo "Missing result or baseline. Run: bash scripts/test_dance_smooth_legs.sh $DANCE_REQUEST $DANCE_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$DANCE_RESULT" \
  --original-qpos-npz "$DANCE_BASELINE" --no-assume-object-in-qpos \
  --loop --show-motion-annotations --show-foot-placements "$@"
