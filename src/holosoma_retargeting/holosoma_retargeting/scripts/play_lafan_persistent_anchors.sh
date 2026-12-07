#!/usr/bin/env bash
set -euo pipefail
PA_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PA_PLAYER_DIR/.."
PA_PLAYER_MOTION=dance2_subject1
PA_PLAYER_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then PA_PLAYER_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then PA_PLAYER_FRAMES="$1"; shift; fi
if [[ ! "$PA_PLAYER_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$PA_PLAYER_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a LAFAN motion name and a positive frame count.' >&2
  exit 2
fi
PA_PLAYER_TASK="${PA_PLAYER_MOTION}_persistent_anchors_f0_n${PA_PLAYER_FRAMES}"
PA_PLAYER_OUTPUT="demo_results/g1/lafan_persistent_anchors/$PA_PLAYER_TASK"
if [[ ! -f "$PA_PLAYER_OUTPUT/$PA_PLAYER_TASK.npz" ]]; then
  echo "Missing complete result. Run: bash scripts/test_lafan_persistent_anchors.sh $PA_PLAYER_MOTION $PA_PLAYER_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$PA_PLAYER_OUTPUT/$PA_PLAYER_TASK.npz" \
  --original-qpos-npz "$PA_PLAYER_OUTPUT/${PA_PLAYER_TASK}_before_balance.npz" \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements "$@"
