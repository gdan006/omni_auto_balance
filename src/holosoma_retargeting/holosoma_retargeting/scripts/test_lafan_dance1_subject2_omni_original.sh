#!/usr/bin/env bash
# Original Omni path in this project: full human input, balance disabled, no resume.
set -euo pipefail
OMNI_DANCE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$OMNI_DANCE_SCRIPT_DIR/.."

if [[ ! -f demo_data/lafan/dance1_subject2.npy ]]; then
  echo "Missing input: $PWD/demo_data/lafan/dance1_subject2.npy" >&2
  exit 1
fi

exec python examples/robot_retarget.py \
  --task-type robot_only \
  --robot g1 \
  --data-format lafan \
  --data-path demo_data/lafan \
  --task-name dance1_subject2 \
  --save-dir demo_results/g1/lafan_omni_original/dance1_subject2 \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.001 \
  --retargeter.balance.no-enable
