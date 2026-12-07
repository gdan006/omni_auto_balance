#!/usr/bin/env bash
# Run all raw LAFAN dance clips sequentially; keep going after each motion error.
set -euo pipefail
DANCE_BATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DANCE_BATCH_DIR/.."
exec python examples/batch_lafan_dance_10mm_multiseed.py "$@"
