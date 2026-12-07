#!/usr/bin/env bash
# Height/contact and current-frame velocity constrained flow from human source; default: first 2000 dance2_subject1 frames.
set -euo pipefail
CONTACT_VELOCITY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$CONTACT_VELOCITY_DIR/.."
CONTACT_VELOCITY_MOTION=dance2_subject1
CONTACT_VELOCITY_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then CONTACT_VELOCITY_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then CONTACT_VELOCITY_FRAMES="$1"; shift; fi
if [[ ! "$CONTACT_VELOCITY_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$CONTACT_VELOCITY_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( CONTACT_VELOCITY_FRAMES < 5 )); then
  echo 'Expected a LAFAN motion name and an integer frame count >= 5.' >&2
  exit 2
fi
CONTACT_VELOCITY_PREPARE=false
if [[ "${1:-}" == --prepare-only ]]; then CONTACT_VELOCITY_PREPARE=true; shift; fi
CONTACT_VELOCITY_TASK="${CONTACT_VELOCITY_MOTION}_contact_velocity_f0_n${CONTACT_VELOCITY_FRAMES}"
CONTACT_VELOCITY_OUTPUT="demo_results/g1/lafan_contact_velocity/$CONTACT_VELOCITY_TASK"

python - "$CONTACT_VELOCITY_MOTION" "$CONTACT_VELOCITY_FRAMES" "$CONTACT_VELOCITY_TASK" <<'PY'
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
CONTACT_VELOCITY_COMMAND=(python examples/robot_retarget_contact_velocity.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$CONTACT_VELOCITY_TASK" --save-dir "$CONTACT_VELOCITY_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10
  --double-support.max-attempts 10 --forward-center.center-weight 0
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10)
if [[ "$CONTACT_VELOCITY_PREPARE" == true ]]; then
  printf 'Prepared only; full pipeline command (not started): '
  printf '%q ' "${CONTACT_VELOCITY_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${CONTACT_VELOCITY_COMMAND[@]}" "$@"
