#!/usr/bin/env bash
# Omni contact schedule and adaptive current-frame IK from human source; default: first 2000 dance2_subject1 frames.
set -euo pipefail
ADAPTIVE_CONTACT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ADAPTIVE_CONTACT_DIR/.."
ADAPTIVE_CONTACT_MOTION=dance2_subject1
ADAPTIVE_CONTACT_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then ADAPTIVE_CONTACT_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then ADAPTIVE_CONTACT_FRAMES="$1"; shift; fi
if [[ ! "$ADAPTIVE_CONTACT_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$ADAPTIVE_CONTACT_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( ADAPTIVE_CONTACT_FRAMES < 5 )); then
  echo 'Expected a LAFAN motion name and an integer frame count >= 5.' >&2
  exit 2
fi
ADAPTIVE_CONTACT_PREPARE=false
if [[ "${1:-}" == --prepare-only ]]; then ADAPTIVE_CONTACT_PREPARE=true; shift; fi
ADAPTIVE_CONTACT_TASK="${ADAPTIVE_CONTACT_MOTION}_adaptive_contact_f0_n${ADAPTIVE_CONTACT_FRAMES}"
ADAPTIVE_CONTACT_OUTPUT="demo_results/g1/lafan_adaptive_contact/$ADAPTIVE_CONTACT_TASK"

python - "$ADAPTIVE_CONTACT_MOTION" "$ADAPTIVE_CONTACT_FRAMES" "$ADAPTIVE_CONTACT_TASK" <<'PY'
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
ADAPTIVE_CONTACT_COMMAND=(python examples/robot_retarget_adaptive_contact.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$ADAPTIVE_CONTACT_TASK" --save-dir "$ADAPTIVE_CONTACT_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10
  --double-support.max-attempts 10 --forward-center.center-weight 0
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10)
if [[ "$ADAPTIVE_CONTACT_PREPARE" == true ]]; then
  printf 'Prepared only; full pipeline command (not started): '
  printf '%q ' "${ADAPTIVE_CONTACT_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${ADAPTIVE_CONTACT_COMMAND[@]}" "$@"
