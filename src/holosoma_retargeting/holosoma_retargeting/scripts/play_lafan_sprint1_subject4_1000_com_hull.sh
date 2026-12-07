#!/usr/bin/env bash
set -euo pipefail
COM_HULL_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$COM_HULL_PLAYER_DIR/.."
exec python viser_player.py \
  --qpos-npz demo_results/g1/lafan_com_hull/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz \
  --original-qpos-npz demo_results/g1/lafan_omni_original/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements "$@"
