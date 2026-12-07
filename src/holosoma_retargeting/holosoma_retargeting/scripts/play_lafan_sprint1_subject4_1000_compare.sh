#!/usr/bin/env bash
# Synchronized actual CoM projections: red = best-feasible SOCP; purple = original Omni.
set -euo pipefail
SPRINT_1000_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SPRINT_1000_PLAYER_DIR/.."
SPRINT_1000_CURRENT=demo_results/g1/lafan_socp_best_feasible/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz
SPRINT_1000_ORIGINAL=demo_results/g1/lafan_omni_original/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz
for SPRINT_1000_FILE in "$SPRINT_1000_CURRENT" "$SPRINT_1000_ORIGINAL"; do
  if [[ ! -f "$SPRINT_1000_FILE" ]]; then
    echo "Missing result: $SPRINT_1000_FILE" >&2
    echo 'Retarget using test_lafan_sprint1_subject4_1000_best_feasible.sh and test_lafan_sprint1_subject4_1000_omni_original.sh first.' >&2
    exit 1
  fi
done
exec python viser_player.py \
  --qpos-npz "$SPRINT_1000_CURRENT" \
  --original-qpos-npz "$SPRINT_1000_ORIGINAL" \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos \
  --fps 30 --loop \
  --show-motion-annotations --show-foot-placements "$@"
