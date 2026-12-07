#!/usr/bin/env bash
# Run from an activated hsretargeting environment. No saved robot motion needed.
set -euo pipefail
LAFAN_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$LAFAN_SCRIPT_DIR/.."

python - <<'PY'
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd().parent))
from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.src.utils import extract_foot_sticking_sequence_velocity, transform_y_up_to_z_up

source = Path('demo_data/lafan/dance2_subject1.npy')
if not source.exists():
    raise FileNotFoundError(f'{source}: convert the LAFAN BVH with data_utils/extract_global_positions.py first')
clip = np.load(source)[:300].copy()
if clip.ndim != 3 or clip.shape[1:] != (22, 3) or len(clip) < 5 or not np.isfinite(clip).all():
    raise ValueError('Expected at least five finite LAFAN frames with shape (T, 22, 3)')
cfg = MotionDataConfig(data_format='lafan', robot_type='g1')
prepared = transform_y_up_to_z_up(clip.copy()) * (cfg.default_scale_factor or 1.0)
contacts = extract_foot_sticking_sequence_velocity(prepared, cfg.legacy_constants()['DEMO_JOINTS'], cfg.toe_names)
missing = [i for i, value in enumerate(contacts) if i > 0 and not any(value.values())]
if missing:
    raise ValueError(f'Flight/missing-contact frames {missing}; contact timing was not changed')
destination = source.with_name('dance2_subject1_human300.npy')
np.save(destination, clip)
print(f'Human source test clip: {destination}, {len(clip)} frames')
PY

python examples/robot_retarget_socp_leg10.py \
  --task-type robot_only \
  --robot g1 \
  --data-format lafan \
  --data-path demo_data/lafan \
  --task-name dance2_subject1_human300 \
  --save-dir demo_results/g1/lafan_leg10_human \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.02 \
  --retargeter.balance.preview-source human \
  --retargeter.balance.max-iterations 10 \
  --retargeter.balance.leg-stance-shift-ratio 0.15
