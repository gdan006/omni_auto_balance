#!/usr/bin/env bash
set -euo pipefail
DOREMON_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DOREMON_PLAYER_DIR/.."
DOREMON_RESULT=demo_results/g1/dance_smooth_legs/doremon/doremon.npz
DOREMON_ORIGINAL=demo_results/g1/dance_smooth_legs/doremon/doremon_before_balance.npz
if [[ ! -f "$DOREMON_RESULT" || ! -f "$DOREMON_ORIGINAL" ]]; then
  echo 'Missing result or baseline. Run: bash scripts/test_doremon_smooth_legs.sh' >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$DOREMON_RESULT" \
  --original-qpos-npz "$DOREMON_ORIGINAL" --no-assume-object-in-qpos \
  --loop --show-motion-annotations --show-foot-placements "$@"
