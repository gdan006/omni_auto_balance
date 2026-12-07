#!/usr/bin/env bash
# Usage: bash scripts/test_lafan_com_hull_double_support.sh dance2_subject1 1000 [--prepare-only]
set -euo pipefail
DS_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DS_SCRIPT_DIR/.."
DS_MOTION="${1:-dance2_subject1}"
DS_FRAMES="${2:-1000}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
if [[ ! "$DS_MOTION" =~ ^[a-zA-Z0-9_]+$ ]] || [[ ! "$DS_FRAMES" =~ ^[1-9][0-9]*$ ]] || (( DS_FRAMES < 5 )); then
  echo 'Expected a motion name and an integer frame count >= 5' >&2
  exit 1
fi
DS_PREPARE=false
if [[ "${1:-}" == "--prepare-only" ]]; then DS_PREPARE=true; shift; fi
DS_TASK="${DS_MOTION}_f0_n${DS_FRAMES}"
DS_BASELINE="demo_results/g1/lafan_omni_original/$DS_TASK/$DS_TASK.npz"
DS_OUTPUT="demo_results/g1/lafan_com_hull_double_support_per_frame/$DS_TASK"

python - "$DS_MOTION" "$DS_FRAMES" "$DS_TASK" <<'PY'
import sys
from pathlib import Path
import numpy as np

name, count, task = sys.argv[1], int(sys.argv[2]), sys.argv[3]
source = Path('demo_data/lafan') / f'{name}.npy'
motion = np.load(source, allow_pickle=False)
if motion.ndim != 3 or motion.shape[1:] != (22, 3) or len(motion) < count or not np.isfinite(motion[:count]).all():
    raise ValueError(f'{source}: expected {count} finite source frames with shape (T,22,3)')
np.save(source.with_name(f'{task}.npy'), motion[:count])
full = Path('demo_results/g1/lafan_omni_original') / name / f'{name}.npz'
baseline = full.parent.parent / task / f'{task}.npz'
if not baseline.exists() and full.exists():
    with np.load(full, allow_pickle=False) as saved:
        if len(saved['qpos']) < count or len(saved['human_joints']) < count:
            raise ValueError('Original Omni result does not cover the requested source interval')
        values = dict(qpos=saved['qpos'][:count].copy(), human_joints=saved['human_joints'][:count].copy(),
                      fps=float(saved['fps']) if 'fps' in saved else 30.0)
        if 'cost' in saved:
            values['cost'] = saved['cost'].copy()
    baseline.parent.mkdir(parents=True, exist_ok=True)
    np.savez(baseline, **values)
print(f'Prepared {task}: source frames 0..{count-1}', flush=True)
PY

DS_COMMAND=(python examples/robot_retarget_com_hull_double_support.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$DS_TASK" --save-dir "$DS_OUTPUT"
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300 --com-hull.max-shift 0.30
  --double-support.max-attempts 10 --double-support.thigh-weight 0.10)
if [[ -f "$DS_BASELINE" ]]; then DS_COMMAND+=(--resume-retargeted "$DS_BASELINE"); fi
if [[ "$DS_PREPARE" == true ]]; then
  printf 'Prepared only; no retargeting started. Command: '
  printf '%q ' "${DS_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
"${DS_COMMAND[@]}" "$@"
if [[ ! -f "$DS_BASELINE" ]]; then
  mkdir -p "$(dirname -- "$DS_BASELINE")"
  cp "$DS_OUTPUT/${DS_TASK}_before_balance.npz" "$DS_BASELINE"
fi
