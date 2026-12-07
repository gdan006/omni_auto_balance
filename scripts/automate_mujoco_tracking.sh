#!/usr/bin/env bash
set -euo pipefail
AUTOTRACK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$AUTOTRACK_ROOT"
exec python3 scripts/automate_mujoco_tracking.py "$@"
