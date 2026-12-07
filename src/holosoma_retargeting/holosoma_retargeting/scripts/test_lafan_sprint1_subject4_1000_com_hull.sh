#!/usr/bin/env bash
# Nominal Omni first (or its saved checkpoint), then scan touchdown CoM hulls.
set -euo pipefail
COM_HULL_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$COM_HULL_SCRIPT_DIR/.."
COM_HULL_PREPARE=false
if [[ "${1:-}" == "--prepare-only" ]]; then
  COM_HULL_PREPARE=true
  shift
fi
COM_HULL_NOMINAL=demo_results/g1/lafan_omni_original/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz
COM_HULL_COMMAND=(python examples/robot_retarget_com_hull.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name sprint1_subject4_f0_n1000
  --save-dir demo_results/g1/lafan_com_hull/sprint1_subject4_f0_n1000
  --task-config.ground-range -10 10
  --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300
  --com-hull.max-iterations 10 --com-hull.lead-frames 10 --com-hull.max-shift 0.30)
if [[ "$COM_HULL_PREPARE" == true ]]; then
  bash "$COM_HULL_SCRIPT_DIR/test_lafan_sprint1_subject4_1000_omni_original.sh" --prepare-only
  if [[ -f "$COM_HULL_NOMINAL" ]]; then
    COM_HULL_COMMAND+=(--resume-retargeted "$COM_HULL_NOMINAL")
  fi
  printf 'CoM-hull command (not started): '
  printf '%q ' "${COM_HULL_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
if [[ ! -f "$COM_HULL_NOMINAL" ]]; then
  bash "$COM_HULL_SCRIPT_DIR/test_lafan_sprint1_subject4_1000_omni_original.sh"
fi
COM_HULL_COMMAND+=(--resume-retargeted "$COM_HULL_NOMINAL")
exec "${COM_HULL_COMMAND[@]}" "$@"
