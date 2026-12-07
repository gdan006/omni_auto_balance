#!/usr/bin/env bash
# Full sprint motion with the existing separate SOCP -> source offsets -> Omni IK flow.
set -euo pipefail
LAFAN_SPRINT_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$LAFAN_SPRINT_SCRIPT_DIR/.."
LAFAN_SPRINT_PREPARE_ONLY=false
LAFAN_SPRINT_FRAMES=8194
while [[ $# -gt 0 ]]; do
  case "$1" in
    --prepare-only) LAFAN_SPRINT_PREPARE_ONLY=true; shift ;;
    --frames)
      LAFAN_SPRINT_FRAMES="${2:-}"
      if [[ ! "$LAFAN_SPRINT_FRAMES" =~ ^[1-9][0-9]*$ ]] ||
         (( LAFAN_SPRINT_FRAMES < 5 || LAFAN_SPRINT_FRAMES > 8194 )); then
        echo '--frames must be an integer between 5 and 8194' >&2
        exit 1
      fi
      shift 2 ;;
    *) break ;;
  esac
done
LAFAN_SPRINT_TASK=sprint1_subject4
if (( LAFAN_SPRINT_FRAMES < 8194 )); then
  LAFAN_SPRINT_TASK="sprint1_subject4_f0_n${LAFAN_SPRINT_FRAMES}"
fi

python - "$LAFAN_SPRINT_FRAMES" "$LAFAN_SPRINT_TASK" <<'PY'
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root.parent))
sys.path.insert(0, str(root / 'ubisoft-laforge-animation-dataset'))
from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.data_utils.extract_global_positions import extract_global_positions

destination = root / 'demo_data/lafan/sprint1_subject4.npy'
if not destination.exists():
    archive = root / 'ubisoft-laforge-animation-dataset/lafan1/lafan1.zip'
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(prefix='lafan-sprint-') as temporary:
        members = [name for name in bundle.namelist() if Path(name).name == 'sprint1_subject4.bvh']
        if len(members) != 1:
            raise ValueError(f'Expected one sprint1_subject4.bvh; found {len(members)}')
        bvh = Path(temporary) / 'sprint1_subject4.bvh'
        bvh.write_bytes(bundle.read(members[0]))
        result = extract_global_positions(str(bvh))
        # Match landmarks by name: the BVH and retarget constants order L/R differently.
        cfg = MotionDataConfig(data_format='lafan', robot_type='g1')
        names = [name.replace('ToeBase', 'Toe') for name in cfg.resolved_demo_joints]
        order = [result['joint_names'].index(name) for name in names]
        positions = result['positions'][:, order]
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, positions)
motion = np.load(destination, allow_pickle=False)
if motion.shape != (8194, 22, 3) or not np.isfinite(motion).all():
    raise ValueError(f'Expected full finite sprint motion (8194, 22, 3); got {motion.shape}')
count = int(sys.argv[1])
if count < len(motion):
    destination = destination.with_name(f'{sys.argv[2]}.npy')
    np.save(destination, motion[:count])
print(f'Human input: {destination}; {count} frames (0..{count-1})', flush=True)
PY

LAFAN_SPRINT_COMMAND=(
  python examples/robot_retarget_socp_leg10.py
  --task-type robot_only --robot g1 --data-format lafan
  --data-path demo_data/lafan --task-name "$LAFAN_SPRINT_TASK"
  --save-dir "demo_results/g1/lafan_socp_padding10cm/$LAFAN_SPRINT_TASK"
  --task-config.ground-range -10 10
  --retargeter.foot-sticking-tolerance 0.02
  --retargeter.balance.preview-source human
  --retargeter.balance.xcom-support-padding 0.10
  --retargeter.balance.max-iterations 10
  --retargeter.balance.leg-stance-shift-ratio 0.15
)
if [[ "$LAFAN_SPRINT_PREPARE_ONLY" == true ]]; then
  printf 'Prepared only; no retargeting started. Command: '
  printf '%q ' "${LAFAN_SPRINT_COMMAND[@]}" "$@"
  printf '\n'
  exit 0
fi
exec "${LAFAN_SPRINT_COMMAND[@]}" "$@"
