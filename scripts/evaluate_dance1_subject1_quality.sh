#!/usr/bin/env bash
# Extended metrics, saved checkpoint evaluation/reset conditions, 16k pair by default.
set -eo pipefail
QUALITY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$QUALITY_ROOT"
export HOLOSOMA_PAIR_OMNI_CHECKPOINT="${HOLOSOMA_PAIR_OMNI_CHECKPOINT:-$QUALITY_ROOT/src/holosoma/holosoma/omni/model_16000.pt}"
export HOLOSOMA_PAIR_BALANCE_CHECKPOINT="${HOLOSOMA_PAIR_BALANCE_CHECKPOINT:-$QUALITY_ROOT/src/holosoma/holosoma/current_pipeline/model_16000.pt}"
export HOLOSOMA_PAIR_OMNI_LABEL="${HOLOSOMA_PAIR_OMNI_LABEL:-Omni original 16k}"
export HOLOSOMA_PAIR_BALANCE_LABEL="${HOLOSOMA_PAIR_BALANCE_LABEL:-Omni + balance 16k}"
export HOLOSOMA_PAIR_QUALITY=1
unset HOLOSOMA_PAIR_PELVIS_Z HOLOSOMA_PAIR_BODY_GROUND
export PYTHONPATH="$QUALITY_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
export MPLBACKEND=Agg
exec "$QUALITY_ROOT/.venvs/newrepo_mujoco_eval/bin/python" "$QUALITY_ROOT/scripts/evaluate_newrepo_mujoco_pair.py" \
 --trials 50 --output-dir "$QUALITY_ROOT/eval_results/dance1_subject1_quality_50runs" "$@"
