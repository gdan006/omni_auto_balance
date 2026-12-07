#!/usr/bin/env bash
# New paired 20k checkpoints; body-ground reset, no tracking termination.
set -eo pipefail
EVAL20_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EVAL20_ROOT"
export HOLOSOMA_PAIR_OMNI_CHECKPOINT="$EVAL20_ROOT/dance1_pair_resume_16000/original/holosoma-wbt/20261203_082413-g1-dance1-subject1-original-resume-16000-plus-4000-locomotion/model_19999.pt"
export HOLOSOMA_PAIR_BALANCE_CHECKPOINT="$EVAL20_ROOT/dance1_pair_resume_16000/balance/holosoma-wbt/20261203_104743-g1-dance1-subject1-balance-resume-16000-plus-4000-locomotion/model_19999.pt"
export HOLOSOMA_PAIR_BODY_GROUND=1
export HOLOSOMA_PAIR_OMNI_LABEL='Omni original 20k (new)'
export HOLOSOMA_PAIR_BALANCE_LABEL='Omni + balance 20k (new)'
export PYTHONPATH="$EVAL20_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
export MPLBACKEND=Agg
exec "$EVAL20_ROOT/.venvs/newrepo_mujoco_eval/bin/python" "$EVAL20_ROOT/scripts/evaluate_newrepo_mujoco_pair.py" --trials 50 \
  --output-dir "$EVAL20_ROOT/eval_results/dance1_subject1_new20k_body_ground_50runs" "$@"
