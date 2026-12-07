#!/usr/bin/env bash
# New output variant; original Omni nominal stage and footstep search are retained.
set -euo pipefail
FIXED_XY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FIXED_XY_DIR"
FIXED_XY_MOTION=dance1_subject1
FIXED_XY_FRAMES=3945
if [[ $# -gt 0 && "$1" != --* ]]; then FIXED_XY_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then FIXED_XY_FRAMES="$1"; shift; fi
if [[ ! "$FIXED_XY_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$FIXED_XY_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( FIXED_XY_FRAMES < 5 )); then
  echo 'Expected motion name and frame count >= 5' >&2
  exit 2
fi
FIXED_XY_PREPARE=false
if [[ "${1:-}" == --prepare-only ]]; then FIXED_XY_PREPARE=true; shift; fi
FIXED_XY_TASK="${FIXED_XY_MOTION}_fixed_touchdown_xy_f0_n${FIXED_XY_FRAMES}"
FIXED_XY_OUTPUT="demo_results/g1/lafan_fixed_touchdown_xy/$FIXED_XY_TASK"
python - "$FIXED_XY_MOTION" "$FIXED_XY_FRAMES" "$FIXED_XY_TASK" <<'PY'
from pathlib import Path
import sys
import numpy as np
motion, count, task = sys.argv[1], int(sys.argv[2]), sys.argv[3]
path = Path('demo_data/lafan') / f'{motion}.npy'
source = np.load(path, allow_pickle=False, mmap_mode='r')
if source.ndim != 3 or source.shape[1:] != (22, 3) or len(source) < count:
    raise ValueError(f'{path}: insufficient/invalid source motion: {source.shape}')
clip = np.asarray(source[:count])
if not np.isfinite(clip).all():
    raise ValueError('Nonfinite human motion')
np.save(path.with_name(f'{task}.npy'), clip)
print(f'Human source: {motion}, {count}/{len(source)} frames; fresh original Omni stage, then fixed-touchdown balance.')
PY
FIXED_XY_COMMAND=(python examples/robot_retarget_fixed_touchdown_xy.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$FIXED_XY_TASK" --save-dir "$FIXED_XY_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10
  --double-support.max-attempts 10 --forward-center.center-weight 0
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10)
if [[ "$FIXED_XY_PREPARE" == true ]]; then
  printf 'Prepared command: '
  printf '%q ' "${FIXED_XY_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${FIXED_XY_COMMAND[@]}" "$@"
