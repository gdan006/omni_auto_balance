#!/usr/bin/env bash
set -euo pipefail
DS_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DS_PLAYER_DIR/.."
DS_PLAYER_MOTION="${1:-dance2_subject1}"
DS_PLAYER_FRAMES="${2:-1000}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
DS_PLAYER_TASK="${DS_PLAYER_MOTION}_f0_n${DS_PLAYER_FRAMES}"
exec python viser_player.py \
  --qpos-npz "demo_results/g1/lafan_com_hull_double_support_per_frame/$DS_PLAYER_TASK/$DS_PLAYER_TASK.npz" \
  --original-qpos-npz "demo_results/g1/lafan_omni_original/$DS_PLAYER_TASK/$DS_PLAYER_TASK.npz" \
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements "$@"
