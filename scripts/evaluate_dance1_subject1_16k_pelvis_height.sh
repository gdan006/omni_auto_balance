#!/usr/bin/env bash
# Dance1 subject1: paired 16k PT checkpoints; pelvis world Z threshold only + timeout.
set -eo pipefail
PELVIS16_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PELVIS16_ROOT"
export HOLOSOMA_PAIR_OMNI_CHECKPOINT="$PELVIS16_ROOT/src/holosoma/holosoma/omni/model_16000.pt"
export HOLOSOMA_PAIR_BALANCE_CHECKPOINT="$PELVIS16_ROOT/src/holosoma/holosoma/current_pipeline/model_16000.pt"
export HOLOSOMA_PAIR_OMNI_LABEL='Omni original 16k'
export HOLOSOMA_PAIR_BALANCE_LABEL='Omni + balance 16k'
export HOLOSOMA_PAIR_PELVIS_Z="${PELVIS_Z_THRESHOLD:-0}"
unset HOLOSOMA_PAIR_BODY_GROUND
export PYTHONPATH="$PELVIS16_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
export MPLBACKEND=Agg
exec "$PELVIS16_ROOT/.venvs/newrepo_mujoco_eval/bin/python" "$PELVIS16_ROOT/scripts/evaluate_newrepo_mujoco_pair.py" \
  --trials 50 --output-dir "$PELVIS16_ROOT/eval_results/dance1_subject1_16k_pelvis_z_${HOLOSOMA_PAIR_PELVIS_Z}_50runs" "$@"
