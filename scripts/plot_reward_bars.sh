#!/usr/bin/env bash
set -eo pipefail
REWARD_BARS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REWARD_BARS_ROOT"
source scripts/source_mujoco_setup.sh
exec python scripts/plot_reward_bars.py "$@"
