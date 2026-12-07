#!/usr/bin/env bash
set -eo pipefail
R1_OMNI_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R1_OMNI_DIR"
R1_OMNI_MOTION="${1:-dance1_subject1}"
R1_OMNI_FRAMES="${2:-500}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
exec python examples/robot_retarget_r1_original.py --task-name "$R1_OMNI_MOTION" --frames "$R1_OMNI_FRAMES" "$@"
