#!/usr/bin/env bash
# First 1000 dance frames: nominal Omni -> touchdown CoM hull scan -> foot correction.
set -euo pipefail
DANCE_COM_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DANCE_COM_SCRIPT_DIR/.."
DANCE_COM_PREPARE=false
if [[ "${1:-}" == "--prepare-only" ]]; then
  DANCE_COM_PREPARE=true
  shift
fi
DANCE_COM_BASELINE=demo_results/g1/lafan_omni_original/dance2_subject1_f0_n1000/dance2_subject1_f0_n1000.npz
DANCE_COM_OUTPUT=demo_results/g1/lafan_com_hull/dance2_subject1_f0_n1000

python - <<'PY'
from pathlib import Path
import numpy as np

source = Path('demo_data/lafan/dance2_subject1.npy')
motion = np.load(source, allow_pickle=False)
if motion.ndim != 3 or motion.shape[1:] != (22, 3) or len(motion) < 1000 or not np.isfinite(motion[:1000]).all():
    raise ValueError(f'{source}: expected at least 1000 finite frames with shape (T,22,3)')
clip = source.with_name('dance2_subject1_f0_n1000.npy')
np.save(clip, motion[:1000])
print(f'Input: {clip}, frames 0..999', flush=True)
full = Path('demo_results/g1/lafan_omni_original/dance2_subject1/dance2_subject1.npz')
baseline = full.parent.parent / 'dance2_subject1_f0_n1000/dance2_subject1_f0_n1000.npz'
if not baseline.exists() and full.exists():
    with np.load(full, allow_pickle=False) as saved:
        if len(saved['qpos']) < 1000 or len(saved['human_joints']) < 1000:
            raise ValueError('Original Omni result does not cover frames 0..999')
        values = dict(qpos=saved['qpos'][:1000].copy(), human_joints=saved['human_joints'][:1000].copy(),
                      fps=float(saved['fps']) if 'fps' in saved else 30.0)
        if 'cost' in saved:
            values['cost'] = saved['cost'].copy()
    baseline.parent.mkdir(parents=True, exist_ok=True)
    np.savez(baseline, **values)
    print(f'Prepared 1000-frame baseline from full Omni: {baseline}', flush=True)
PY

DANCE_COM_COMMAND=(python examples/robot_retarget_com_hull.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name dance2_subject1_f0_n1000
  --save-dir "$DANCE_COM_OUTPUT"
  --task-config.ground-range -10 10
  --retargeter.foot-sticking-tolerance 0.001
  --retargeter.balance.ik-swing-weight 300
  --com-hull.max-iterations 10 --com-hull.lead-frames 10 --com-hull.max-shift 0.30)
if [[ -f "$DANCE_COM_BASELINE" ]]; then
  DANCE_COM_COMMAND+=(--resume-retargeted "$DANCE_COM_BASELINE")
fi
if [[ "$DANCE_COM_PREPARE" == true ]]; then
  printf 'Prepared only; no retargeting started. Command: '
  printf '%q ' "${DANCE_COM_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
"${DANCE_COM_COMMAND[@]}" "$@"
# If no baseline existed, this run performed nominal Omni first; retain its
# actual checkpoint separately for the two-CoM comparison player.
if [[ ! -f "$DANCE_COM_BASELINE" ]]; then
  mkdir -p "$(dirname -- "$DANCE_COM_BASELINE")"
  cp "$DANCE_COM_OUTPUT/dance2_subject1_f0_n1000_before_balance.npz" "$DANCE_COM_BASELINE"
fi
