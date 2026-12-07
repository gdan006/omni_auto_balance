#!/usr/bin/env bash
set -euo pipefail
ANGLE_QUICK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ANGLE_QUICK_DIR/.."
exec python examples/test_saved_omni_angles.py \
  --frames 2000 --task-config.ground-range -10 10 \
  --forward-center.angular-fallback --forward-center.center-weight 0 \
  --forward-center.preferred-max-shift 0.60 --double-support.max-attempts 10 \
  --retargeter.balance.ik-swing-weight 300 "$@"
