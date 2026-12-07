#!/usr/bin/env bash
# Activate hsretargeting, then run this script. Arguments are passed to the batch runner.
set -euo pipefail
LAFAN_DANCE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$LAFAN_DANCE_SCRIPT_DIR/test_lafan_dances.py" "$@"
