#!/usr/bin/env bash
set -euo pipefail
SL_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SL_SCRIPT_DIR/.."
SL_MOTION="${1:-dance2_subject1}"
SL_FRAMES="${2:-1000}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
SL_PREPARE=false
if [[ "${1:-}" == "--prepare-only" ]]; then SL_PREPARE=true; shift; fi
bash "$SL_SCRIPT_DIR/test_lafan_com_hull_double_support.sh" "$SL_MOTION" "$SL_FRAMES" --prepare-only > /dev/null
SL_TASK="${SL_MOTION}_f0_n${SL_FRAMES}"
SL_BASELINE="demo_results/g1/lafan_omni_original/$SL_TASK/$SL_TASK.npz"
SL_OUTPUT="demo_results/g1/lafan_smooth_legs/$SL_TASK"
SL_COMMAND=(python examples/robot_retarget_smooth_legs.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$SL_TASK" --save-dir "$SL_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --forward-center.center-weight 0
  --forward-center.preferred-max-shift 0.60 --smooth-leg.lead-frames 10)
if [[ -f "$SL_BASELINE" ]]; then SL_COMMAND+=(--resume-retargeted "$SL_BASELINE"); fi
if [[ "$SL_PREPARE" == true ]]; then
  printf 'Smooth-leg command (not started): '
  printf '%q ' "${SL_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
"${SL_COMMAND[@]}" "$@"
if [[ ! -f "$SL_BASELINE" ]]; then
  mkdir -p "$(dirname -- "$SL_BASELINE")"
  cp "$SL_OUTPUT/${SL_TASK}_before_balance.npz" "$SL_BASELINE"
fi
