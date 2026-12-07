#!/usr/bin/env bash
# Omni contact schedule + 10 mm sole clearance, adaptive current-frame IK; default: first 2000 dance2_subject1 frames.
set -euo pipefail
OMNI_HEIGHT_10MM_MULTISEED_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$OMNI_HEIGHT_10MM_MULTISEED_DIR/.."
OMNI_HEIGHT_10MM_MULTISEED_MOTION=dance2_subject1
OMNI_HEIGHT_10MM_MULTISEED_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then OMNI_HEIGHT_10MM_MULTISEED_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then OMNI_HEIGHT_10MM_MULTISEED_FRAMES="$1"; shift; fi
if [[ ! "$OMNI_HEIGHT_10MM_MULTISEED_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$OMNI_HEIGHT_10MM_MULTISEED_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( OMNI_HEIGHT_10MM_MULTISEED_FRAMES < 5 )); then
  echo 'Expected a LAFAN motion name and an integer frame count >= 5.' >&2
  exit 2
fi
OMNI_HEIGHT_10MM_MULTISEED_PREPARE=false
if [[ "${1:-}" == --prepare-only ]]; then OMNI_HEIGHT_10MM_MULTISEED_PREPARE=true; shift; fi
OMNI_HEIGHT_10MM_MULTISEED_TASK="${OMNI_HEIGHT_10MM_MULTISEED_MOTION}_r1_10mm_multiseed_f0_n${OMNI_HEIGHT_10MM_MULTISEED_FRAMES}"
OMNI_HEIGHT_10MM_MULTISEED_OUTPUT="demo_results/r1/lafan_robot_points_initial/$OMNI_HEIGHT_10MM_MULTISEED_TASK"

python - "$OMNI_HEIGHT_10MM_MULTISEED_MOTION" "$OMNI_HEIGHT_10MM_MULTISEED_FRAMES" "$OMNI_HEIGHT_10MM_MULTISEED_TASK" <<'PY'
from pathlib import Path
import sys
import numpy as np

name, count, task = sys.argv[1], int(sys.argv[2]), sys.argv[3]
path = Path('demo_data/lafan') / f'{name}.npy'
source = np.load(path, allow_pickle=False, mmap_mode='r')
if source.ndim != 3 or source.shape[1:] != (22, 3) or len(source) < count:
    raise ValueError(f'{path}: expected at least {count} frames with shape (T,22,3); got {source.shape}')
clip = source[:count]
if not np.isfinite(clip).all():
    raise ValueError(f'{path}: source clip contains NaN/Inf')
np.save(path.with_name(f'{task}.npy'), clip)
print(f'Full pipeline source: {name}, frames 0..{count-1}; no saved robot motion reused.', flush=True)
PY

# No automatic --resume-retargeted: source cropping and nominal IK use the same
# floor normalization, and this launcher genuinely executes the full pipeline.
OMNI_HEIGHT_10MM_MULTISEED_COMMAND=(python examples/robot_retarget_r1_multiseed.py
  --task-type robot_only --robot r1 --data-format lafan
  --data-path demo_data/lafan --task-name "$OMNI_HEIGHT_10MM_MULTISEED_TASK" --save-dir "$OMNI_HEIGHT_10MM_MULTISEED_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.smooth-weight 0.8
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10
  --double-support.max-attempts 10 --forward-center.center-weight 0
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10)
if [[ "$OMNI_HEIGHT_10MM_MULTISEED_PREPARE" == true ]]; then
  printf 'Prepared only; full pipeline command (not started): '
  printf '%q ' "${OMNI_HEIGHT_10MM_MULTISEED_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${OMNI_HEIGHT_10MM_MULTISEED_COMMAND[@]}" "$@"
