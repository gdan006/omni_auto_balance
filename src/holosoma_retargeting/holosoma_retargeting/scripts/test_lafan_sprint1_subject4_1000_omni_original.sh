#!/usr/bin/env bash
set -euo pipefail
SPRINT_1000_OMNI_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SPRINT_1000_OMNI_DIR/test_lafan_sprint1_subject4_omni_original.sh" --frames 1000 "$@"
