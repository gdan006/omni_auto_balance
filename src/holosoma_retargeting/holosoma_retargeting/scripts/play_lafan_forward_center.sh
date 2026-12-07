#!/usr/bin/env bash
set -euo pipefail
FC_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$FC_PLAYER_DIR/.."
FC_PLAYER_MOTION="${1:-dance2_subject1}"
FC_PLAYER_FRAMES="${2:-1000}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
FC_PLAYER_TASK="${FC_PLAYER_MOTION}_f0_n${FC_PLAYER_FRAMES}"
FC_PLAYER_RESULT="demo_results/g1/lafan_com_hull_forward_containment/$FC_PLAYER_TASK/$FC_PLAYER_TASK.npz"
FC_PLAYER_LEGACY="demo_results/g1/lafan_com_hull_forward_center/$FC_PLAYER_TASK/$FC_PLAYER_TASK.npz"
FC_PLAYER_BASELINE="demo_results/g1/lafan_omni_original/$FC_PLAYER_TASK/$FC_PLAYER_TASK.npz"
if [[ ! -f "$FC_PLAYER_RESULT" ]]; then
  if [[ -f "$FC_PLAYER_LEGACY" ]]; then
    FC_PLAYER_RESULT="$FC_PLAYER_LEGACY"
    echo 'Chưa có kết quả forward_containment (không ép CoM về tâm).' >&2
    echo 'Đang replay kết quả forward_center đã có; đây là phiên bản trước.' >&2
  else
    echo "Không tìm thấy kết quả: $FC_PLAYER_RESULT" >&2
    echo "Chạy trước: bash scripts/test_lafan_forward_center.sh $FC_PLAYER_MOTION $FC_PLAYER_FRAMES" >&2
    exit 1
  fi
fi
if [[ ! -f "$FC_PLAYER_BASELINE" ]]; then
  echo "Không có Omni gốc để so sánh: $FC_PLAYER_BASELINE" >&2
  exit 1
fi
FC_PLAYER_COMMAND=(python viser_player.py
  --qpos-npz "$FC_PLAYER_RESULT" --original-qpos-npz "$FC_PLAYER_BASELINE"
  --no-assume-object-in-qpos --loop --show-motion-annotations --show-foot-placements)
echo "Replay: $FC_PLAYER_RESULT"
if [[ "${1:-}" == "--prepare-only" ]]; then
  shift
  printf 'Replay command (not started): '
  printf '%q ' "${FC_PLAYER_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${FC_PLAYER_COMMAND[@]}" "$@"
