#!/usr/bin/env bash
# Compatibility launcher: R1 SMPLH-equivalent points; original human source and nominal Omni.
set -euo pipefail
R1_HEIGHT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
R1_HEIGHT_MOTION="${1:-dance1_subject1}"
R1_HEIGHT_FRAMES="${2:-500}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
R1_HEIGHT_PREPARE=()
if [[ "${1:-}" == --prepare-only ]]; then R1_HEIGHT_PREPARE=(--prepare-only); shift; fi
exec bash "$R1_HEIGHT_DIR/test_lafan_r1_multiseed.sh" "$R1_HEIGHT_MOTION" "$R1_HEIGHT_FRAMES" \
  "${R1_HEIGHT_PREPARE[@]}" \
  --save-dir "demo_results/r1/lafan_robot_points_initial/${R1_HEIGHT_MOTION}_r1_10mm_multiseed_f0_n${R1_HEIGHT_FRAMES}" \
  "$@"
