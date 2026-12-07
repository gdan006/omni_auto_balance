#!/usr/bin/env bash
# Recovered 2026-10-25 R1 settings: SMPLH tracking points, smooth=.8, ankle-roll cost=5.
# No source offsets, added heels, target Z drop, or balance pass.
set -euo pipefail
R1_LEGACY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$R1_LEGACY_DIR/.."
exec python examples/robot_retarget_r1_nominal_live.py \
  --task-type robot_only --robot r1 --data-format smplh \
  --data-path demo_data/OMOMO_new --task-name sub3_largebox_003 \
  --save-dir demo_results/r1/robot_only/omomo_legacy_profile_retest \
  --retargeter.smooth-weight 0.8 --retargeter.foot-sticking-tolerance 0.001 \
  "$@"
