#!/usr/bin/env bash
set -eo pipefail
COM_HULL_PLOT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$COM_HULL_PLOT_ROOT"
source scripts/source_mujoco_setup.sh
exec python scripts/plot_com_hull_max_distance.py "$@"
