#!/usr/bin/env bash
# Red: corrected CoM. Purple: original Omni CoM. Both projected onto the ground.
set -euo pipefail
SPRINT_COMPARE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SPRINT_COMPARE_SCRIPT_DIR/.."
SPRINT_COMPARE_ORIGINAL=demo_results/g1/lafan_omni_original/sprint1_subject4_f0_n3000/sprint1_subject4_f0_n3000.npz
if [[ ! -f "$SPRINT_COMPARE_ORIGINAL" ]]; then
  echo "Missing original Omni result: $SPRINT_COMPARE_ORIGINAL" >&2
  echo 'Run: bash scripts/test_lafan_sprint1_subject4_omni_original.sh' >&2
  exit 1
fi
exec bash "$SPRINT_COMPARE_SCRIPT_DIR/play_lafan_sprint1_subject4.sh" \
  --original-qpos-npz "$SPRINT_COMPARE_ORIGINAL" "$@"
