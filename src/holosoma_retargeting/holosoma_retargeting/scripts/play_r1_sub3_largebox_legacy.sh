#!/usr/bin/env bash
set -euo pipefail
R1_LEGACY_PLAY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$R1_LEGACY_PLAY_DIR/.."
exec python viser_player.py \
  --qpos-npz demo_results/r1/robot_only/omomo_legacy_profile_retest/sub3_largebox_003.npz \
  --robot-urdf models/r1/r1_26dof.urdf --robot-xml models/r1/r1_26dof.xml \
  --no-assume-object-in-qpos --loop "$@"
