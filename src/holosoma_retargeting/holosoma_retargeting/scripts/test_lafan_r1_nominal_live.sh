#!/usr/bin/env bash
# R1 SMPLH-equivalent tracking points + nominal Omni, live IK; source unchanged; no balance.
set -euo pipefail
R1_LIVE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$R1_LIVE_DIR/.."
R1_LIVE_MOTION="${1:-dance1_subject1}"
R1_LIVE_FRAMES="${2:-500}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
if [[ ! "$R1_LIVE_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$R1_LIVE_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( R1_LIVE_FRAMES < 5 )); then
  echo 'Expected a LAFAN motion name and a frame count >= 5.' >&2
  exit 2
fi
R1_LIVE_TASK="${R1_LIVE_MOTION}_r1_nominal_live_f0_n${R1_LIVE_FRAMES}"
python - "$R1_LIVE_MOTION" "$R1_LIVE_FRAMES" "$R1_LIVE_TASK" <<'PY'
from pathlib import Path
import sys
import numpy as np
name, count, task = sys.argv[1], int(sys.argv[2]), sys.argv[3]
path = Path('demo_data/lafan') / f'{name}.npy'
source = np.load(path, allow_pickle=False, mmap_mode='r')
if source.ndim != 3 or source.shape[1:] != (22, 3) or len(source) < count:
    raise ValueError(f'Expected at least {count} source frames, shape (T,22,3); got {source.shape}')
clip = source[:count]
if not np.isfinite(clip).all():
    raise ValueError('Source contains NaN/Inf')
np.save(path.with_name(f'{task}.npy'), clip)
PY
exec python examples/robot_retarget_r1_nominal_live.py \
  --task-type robot_only --robot r1 --data-format lafan \
  --data-path demo_data/lafan --task-name "$R1_LIVE_TASK" \
  --save-dir "demo_results/r1/lafan_robot_points_initial_live_uniform/$R1_LIVE_TASK" \
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001 \
  --retargeter.smooth-weight 0.8 \
  "$@"
