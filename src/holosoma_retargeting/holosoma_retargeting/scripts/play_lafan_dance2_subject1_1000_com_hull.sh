#!/usr/bin/env bash
set -euo pipefail
DANCE_COM_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DANCE_COM_PLAYER_DIR/.."
exec python viser_player.py \
  --qpos-npz demo_results/g1/lafan_com_hull/dance2_subject1_f0_n1000/dance2_subject1_f0_n1000.npz \
  --original-qpos-npz demo_results/g1/lafan_omni_original/dance2_subject1_f0_n1000/dance2_subject1_f0_n1000.npz \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements "$@"
