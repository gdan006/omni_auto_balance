#!/usr/bin/env bash
set -euo pipefail
PA_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PA_SCRIPT_DIR/.."
PA_MOTION=dance2_subject1
PA_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then PA_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then PA_FRAMES="$1"; shift; fi
if [[ ! "$PA_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$PA_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( PA_FRAMES < 5 )); then
  echo 'Expected a LAFAN motion and frame count >= 5.' >&2
  exit 2
fi
PA_PREPARE=false
if [[ "${1:-}" == --prepare-only ]]; then PA_PREPARE=true; shift; fi
PA_TASK="${PA_MOTION}_persistent_anchors_f0_n${PA_FRAMES}"
PA_OUTPUT="demo_results/g1/lafan_persistent_anchors/$PA_TASK"
python - "$PA_MOTION" "$PA_FRAMES" "$PA_TASK" <<'PY'
from pathlib import Path
import sys
import numpy as np

name, count, task = sys.argv[1], int(sys.argv[2]), sys.argv[3]
path = Path('demo_data/lafan') / f'{name}.npy'
source = np.load(path, allow_pickle=False, mmap_mode='r')
if source.ndim != 3 or source.shape[1:] != (22, 3) or len(source) < count or not np.isfinite(source[:count]).all():
    raise ValueError(f'{path}: need {count} finite LAFAN frames; got {source.shape}')
np.save(path.with_name(f'{task}.npy'), source[:count])
print(f'Persistent-anchor source: {name}, frames 0..{count-1}', flush=True)
PY
PA_COMMAND=(python examples/robot_retarget_persistent_anchors.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$PA_TASK" --save-dir "$PA_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10
  --double-support.max-attempts 10 --forward-center.center-weight 0
  --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback
  --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10 --anchor.tolerance 0.001)
PA_FULL_TASK="${PA_MOTION}_full_angles_f0_n${PA_FRAMES}"
for PA_BASELINE in "$PA_OUTPUT/omni_original/$PA_TASK.npz" \
  "demo_results/g1/lafan_full_angles/$PA_FULL_TASK/omni_original/$PA_FULL_TASK.npz"; do
  if [[ -f "$PA_BASELINE" ]]; then
    PA_COMMAND+=(--resume-retargeted "$PA_BASELINE")
    break
  fi
done
if [[ "$PA_PREPARE" == true ]]; then
  printf 'Prepared only; persistent-anchor command (not started): '
  printf '%q ' "${PA_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${PA_COMMAND[@]}" "$@"
