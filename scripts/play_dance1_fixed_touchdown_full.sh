#!/usr/bin/env bash
set -eo pipefail
FIXED_TOUCHDOWN_PLAY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FIXED_TOUCHDOWN_PLAY_ROOT"
export CONDA_ENV_NAME=hsretargeting
source scripts/source_retargeting_setup.sh
exec bash src/holosoma_retargeting/holosoma_retargeting/scripts/play_lafan_fixed_touchdown_xy.sh dance1_subject1 3945 "$@"
