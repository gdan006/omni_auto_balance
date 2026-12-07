#!/usr/bin/env bash
# MuJoCo cross-evaluation, 10 paired seeds; no viewer window.
set -eo pipefail
PAIR_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PAIR_ROOT"
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
PAIR_REPO="${HOLOSOMA_EVAL_REPO:-$PAIR_ROOT/new_holosoma/holosoma}"
PAIR_ENV="$PAIR_ROOT/.venvs/newrepo_mujoco_eval"
PAIR_BASE="${PAIR_EVAL_BASE_PYTHON:-$HOME/.holosoma_deps/miniconda3/envs/hsmujoco/bin/python}"
if [[ ! -x "$PAIR_ENV/bin/python" ]]; then
  "$PAIR_BASE" -m venv --system-site-packages "$PAIR_ENV"
fi
"$PAIR_ENV/bin/python" -m pip install --no-deps -e "$PAIR_REPO/src/holosoma"
export HOLOSOMA_EVAL_REPO="$PAIR_REPO"
export MPLBACKEND=Agg
exec "$PAIR_ENV/bin/python" "$PAIR_ROOT/scripts/evaluate_newrepo_mujoco_pair.py" --trials 10 "$@"
