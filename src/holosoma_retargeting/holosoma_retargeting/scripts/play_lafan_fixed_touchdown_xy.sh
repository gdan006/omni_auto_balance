#!/usr/bin/env bash
set -euo pipefail
FIXED_XY_PLAY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FIXED_XY_PLAY_DIR"
FIXED_XY_PLAY_MOTION=dance1_subject1
FIXED_XY_PLAY_FRAMES=3945
if [[ $# -gt 0 && "$1" != --* ]]; then FIXED_XY_PLAY_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then FIXED_XY_PLAY_FRAMES="$1"; shift; fi
if [[ ! "$FIXED_XY_PLAY_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$FIXED_XY_PLAY_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected motion name and positive frame count' >&2
  exit 2
fi
FIXED_XY_PLAY_TASK="${FIXED_XY_PLAY_MOTION}_fixed_touchdown_xy_f0_n${FIXED_XY_PLAY_FRAMES}"
FIXED_XY_PLAY_OUTPUT="demo_results/g1/lafan_fixed_touchdown_xy/$FIXED_XY_PLAY_TASK"
FIXED_XY_PLAY_RESULT="$FIXED_XY_PLAY_OUTPUT/$FIXED_XY_PLAY_TASK.npz"
FIXED_XY_PLAY_ORIGINAL="$FIXED_XY_PLAY_OUTPUT/${FIXED_XY_PLAY_TASK}_before_balance.npz"
if [[ ! -f "$FIXED_XY_PLAY_RESULT" || ! -f "$FIXED_XY_PLAY_ORIGINAL" ]]; then
  echo "Missing results. Retarget first: bash scripts/test_lafan_fixed_touchdown_xy.sh $FIXED_XY_PLAY_MOTION $FIXED_XY_PLAY_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$FIXED_XY_PLAY_RESULT" --original-qpos-npz "$FIXED_XY_PLAY_ORIGINAL" \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements --support-contact-mode recorded "$@"
