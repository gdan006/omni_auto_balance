#!/usr/bin/env bash
# Paired dance1_subject1 16k evaluation using the checkpoints' original eval config.
set -eo pipefail
ORIGINAL16_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ORIGINAL16_ROOT"
export HOLOSOMA_PAIR_OMNI_CHECKPOINT="$ORIGINAL16_ROOT/src/holosoma/holosoma/omni/model_16000.pt"
export HOLOSOMA_PAIR_BALANCE_CHECKPOINT="$ORIGINAL16_ROOT/src/holosoma/holosoma/current_pipeline/model_16000.pt"
export HOLOSOMA_PAIR_OMNI_LABEL='Omni original 16k'
export HOLOSOMA_PAIR_BALANCE_LABEL='Omni + balance 16k'
unset HOLOSOMA_PAIR_PELVIS_Z HOLOSOMA_PAIR_BODY_GROUND
export PYTHONPATH="$ORIGINAL16_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
export MPLBACKEND=Agg
exec "$ORIGINAL16_ROOT/.venvs/newrepo_mujoco_eval/bin/python" "$ORIGINAL16_ROOT/scripts/evaluate_newrepo_mujoco_pair.py" \
  --trials 50 --output-dir "$ORIGINAL16_ROOT/eval_results/dance1_subject1_16k_original_pipeline_50runs" "$@"
