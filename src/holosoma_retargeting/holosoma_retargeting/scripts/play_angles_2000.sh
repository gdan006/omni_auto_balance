#!/usr/bin/env bash
set -euo pipefail
ANGLE_QUICK_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ANGLE_QUICK_PLAYER_DIR/.."
ANGLE_QUICK_TASK=dance2_subject1_angles_2000
ANGLE_QUICK_OUTPUT="demo_results/g1/angle_quick_test/$ANGLE_QUICK_TASK"
if [[ ! -f "$ANGLE_QUICK_OUTPUT/$ANGLE_QUICK_TASK.npz" ]]; then
  echo 'Missing diagnostic output. Run: bash scripts/test_angles_2000.sh' >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$ANGLE_QUICK_OUTPUT/$ANGLE_QUICK_TASK.npz" \
  --original-qpos-npz "$ANGLE_QUICK_OUTPUT/${ANGLE_QUICK_TASK}_input_omni.npz" \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements "$@"
