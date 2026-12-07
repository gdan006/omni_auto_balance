#!/usr/bin/env bash
# Replay the 3000-frame SOCP sprint with the same live overlays as dance playback.
set -euo pipefail
LAFAN_SPRINT_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$LAFAN_SPRINT_PLAYER_DIR/.."
LAFAN_SPRINT_RESULT=demo_results/g1/lafan_socp_padding10cm/sprint1_subject4_f0_n3000/sprint1_subject4_f0_n3000.npz
if [[ ! -f "$LAFAN_SPRINT_RESULT" ]]; then
  echo "Missing retargeted result: $LAFAN_SPRINT_RESULT" >&2
  echo 'Run: bash scripts/test_lafan_sprint1_subject4.sh --frames 3000' >&2
  exit 1
fi
exec python viser_player.py \
  --qpos-npz "$LAFAN_SPRINT_RESULT" \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos \
  --fps 30 --loop \
  --show-motion-annotations \
  --show-foot-placements \
  "$@"
