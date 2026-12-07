#!/usr/bin/env bash
# Recompute item 8 without the two heel points; preserve its mapping and target Z.
set -euo pipefail
R1_NOHEEL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$R1_NOHEEL_DIR/.."
python - <<'PY'
from pathlib import Path
import numpy as np
source = np.load('demo_data/lafan/dance1_subject1.npy', allow_pickle=False)
if source.ndim != 3 or source.shape[1:] != (22, 3) or len(source) < 500:
    raise ValueError('Expected at least 500 LAFAN frames with shape (T,22,3)')
np.save(Path('demo_data/lafan/dance1_subject1_r1_number8_noheel.npy'), source[:500])
PY
exec python examples/robot_retarget_r1_number8_noheel.py \
  --task-type robot_only --robot r1 --data-format lafan \
  --data-path demo_data/lafan --task-name dance1_subject1_r1_number8_noheel \
  --save-dir demo_results/r1/number8_noheel \
  --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001 \
  "$@"
