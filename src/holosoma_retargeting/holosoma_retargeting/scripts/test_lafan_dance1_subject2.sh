#!/usr/bin/env bash
set -euo pipefail
LAFAN_SINGLE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$LAFAN_SINGLE_SCRIPT_DIR/test_lafan_dances.sh" --motions dance1_subject2 "$@"
