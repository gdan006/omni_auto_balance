#!/usr/bin/env bash
set -euo pipefail
SL_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SL_PLAYER_DIR/.."
SL_PLAYER_MOTION="${1:-dance2_subject1}"
SL_PLAYER_FRAMES="${2:-1000}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
SL_PLAYER_TASK="${SL_PLAYER_MOTION}_f0_n${SL_PLAYER_FRAMES}"
SL_PLAYER_RESULT="demo_results/g1/lafan_smooth_legs/$SL_PLAYER_TASK/$SL_PLAYER_TASK.npz"
if [[ ! -f "$SL_PLAYER_RESULT" ]]; then
  echo "Missing result: $SL_PLAYER_RESULT" >&2
  echo "Run: bash scripts/test_lafan_smooth_legs.sh $SL_PLAYER_MOTION $SL_PLAYER_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$SL_PLAYER_RESULT" \
  --original-qpos-npz "demo_results/g1/lafan_omni_original/$SL_PLAYER_TASK/$SL_PLAYER_TASK.npz" \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements "$@"
