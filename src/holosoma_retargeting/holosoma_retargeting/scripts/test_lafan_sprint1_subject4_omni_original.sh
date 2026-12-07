#!/usr/bin/env bash
# Original Omni only on the same source clip; default first 3000 frames, no balance or resume.
set -euo pipefail
OMNI_SPRINT_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$OMNI_SPRINT_SCRIPT_DIR/.."
OMNI_SPRINT_PREPARE_ONLY=false
OMNI_SPRINT_FRAMES=3000
while [[ $# -gt 0 ]]; do
  case "$1" in
    --prepare-only) OMNI_SPRINT_PREPARE_ONLY=true; shift ;;
    --frames)
      OMNI_SPRINT_FRAMES="${2:-}"
      if [[ ! "$OMNI_SPRINT_FRAMES" =~ ^[1-9][0-9]*$ ]] ||
         (( OMNI_SPRINT_FRAMES < 5 || OMNI_SPRINT_FRAMES > 8194 )); then
        echo '--frames must be an integer between 5 and 8194' >&2
        exit 1
      fi
      shift 2 ;;
    *) break ;;
  esac
done
OMNI_SPRINT_TASK=sprint1_subject4
if (( OMNI_SPRINT_FRAMES < 8194 )); then
  OMNI_SPRINT_TASK="sprint1_subject4_f0_n${OMNI_SPRINT_FRAMES}"
fi

# Reuse precisely the source clip used by the corrected motion. This invocation
# only prepares data and prints a command; it never starts balance retargeting.
bash "$OMNI_SPRINT_SCRIPT_DIR/test_lafan_sprint1_subject4.sh" --frames "$OMNI_SPRINT_FRAMES" --prepare-only

OMNI_SPRINT_COMMAND=(
  python examples/robot_retarget.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$OMNI_SPRINT_TASK"
  --save-dir "demo_results/g1/lafan_omni_original/$OMNI_SPRINT_TASK"
  --task-config.ground-range -10 10
  --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.no-enable
)
if [[ "$OMNI_SPRINT_PREPARE_ONLY" == true ]]; then
  printf 'Original Omni command (not started): '
  printf '%q ' "${OMNI_SPRINT_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${OMNI_SPRINT_COMMAND[@]}" "$@"
