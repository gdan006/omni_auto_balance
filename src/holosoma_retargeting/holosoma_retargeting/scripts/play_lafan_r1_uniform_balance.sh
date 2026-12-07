#!/usr/bin/env bash
set -eo pipefail
R1_UNIFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R1_UNIFORM_DIR"
R1_UNIFORM_MOTION="${1:-dance1_subject1}"
R1_UNIFORM_FRAMES="${2:-500}"
if [[ ! "$R1_UNIFORM_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$R1_UNIFORM_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected motion name and positive frame count' >&2; exit 2
fi
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
exec python viser_player.py \
  --qpos-npz "demo_results/r1/nominal_uniform_balance/${R1_UNIFORM_MOTION}_f0_n${R1_UNIFORM_FRAMES}/${R1_UNIFORM_MOTION}.npz" \
  --robot-urdf models/r1/r1_26dof_balance.urdf --robot-xml models/r1/r1_26dof_balance.xml \
  --no-assume-object-in-qpos --no-show-motion-annotations --loop "$@"
