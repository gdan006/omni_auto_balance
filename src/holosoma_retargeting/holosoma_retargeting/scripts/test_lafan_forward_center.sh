#!/usr/bin/env bash
# Usage: bash scripts/test_lafan_forward_center.sh dance2_subject1 1000 [--prepare-only] [CLI flags]
set -euo pipefail
FC_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$FC_SCRIPT_DIR/.."
FC_MOTION="${1:-dance2_subject1}"
FC_FRAMES="${2:-1000}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
FC_PREPARE=false
if [[ "${1:-}" == "--prepare-only" ]]; then FC_PREPARE=true; shift; fi
# This only prepares the same input/baseline; it does not run the previous method.
bash "$FC_SCRIPT_DIR/test_lafan_com_hull_double_support.sh" "$FC_MOTION" "$FC_FRAMES" --prepare-only > /dev/null
FC_TASK="${FC_MOTION}_f0_n${FC_FRAMES}"
FC_BASELINE="demo_results/g1/lafan_omni_original/$FC_TASK/$FC_TASK.npz"
FC_OUTPUT="demo_results/g1/lafan_com_hull_forward_containment/$FC_TASK"
FC_COMMAND=(python examples/robot_retarget_forward_center.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$FC_TASK" --save-dir "$FC_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --com-hull.max-shift 0.30
  --double-support.max-attempts 10 --forward-center.preferred-max-shift 0.60
  --forward-center.center-weight 0)
if [[ -f "$FC_BASELINE" ]]; then FC_COMMAND+=(--resume-retargeted "$FC_BASELINE"); fi
if [[ "$FC_PREPARE" == true ]]; then
  printf 'Forward-center command (not started): '
  printf '%q ' "${FC_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
"${FC_COMMAND[@]}" "$@"
if [[ ! -f "$FC_BASELINE" ]]; then
  mkdir -p "$(dirname -- "$FC_BASELINE")"
  cp "$FC_OUTPUT/${FC_TASK}_before_balance.npz" "$FC_BASELINE"
fi
