#!/usr/bin/env bash
# Next paired batch: 10 Omni-20k and 10 balance-16k trials, seeds 101..110 (different from the prior seeds 1..10).
set -eo pipefail
DANCE_20K_NEXT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DANCE_20K_NEXT_OUTPUT="$DANCE_20K_NEXT_ROOT/eval_results/dance1_subject1_omni20000_vs_balance16000_mujoco_seeds101_110"
DANCE_20K_NEXT_WORKERS=2
DANCE_20K_NEXT_FLAGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --workers|--output-dir)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      if [[ "$1" == --workers ]]; then DANCE_20K_NEXT_WORKERS="$2"; else DANCE_20K_NEXT_OUTPUT="$2"; fi
      shift 2 ;;
    --aggregate-only|--rerun) DANCE_20K_NEXT_FLAGS+=("$1"); shift ;;
    *) echo "Usage: bash scripts/evaluate_mujoco_omni20000_balance16000_next10.sh [--workers N] [--output-dir PATH] [--aggregate-only|--rerun]" >&2; exit 2 ;;
  esac
done
cd "$DANCE_20K_NEXT_ROOT"
for DANCE_20K_NEXT_FILE in \
  src/holosoma/holosoma/omni/model_19999.pt \
  src/holosoma/holosoma/current_pipeline/model_16000.pt \
  converted_results/dance1_subject1_3945/omni_original/dance1_subject1.npz \
  converted_results/dance1_subject1_3945/current_pipeline/dance1_subject1.npz; do
  [[ -f "$DANCE_20K_NEXT_FILE" ]] || { echo "Missing file: $DANCE_20K_NEXT_FILE" >&2; exit 1; }
done
export CONDA_ENV_NAME=hsmujoco
source scripts/source_mujoco_setup.sh
set -u
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/evaluate_mujoco_50runs.py \
  --omni-checkpoint "$DANCE_20K_NEXT_ROOT/src/holosoma/holosoma/omni/model_19999.pt" \
  --current-pipeline-checkpoint "$DANCE_20K_NEXT_ROOT/src/holosoma/holosoma/current_pipeline/model_16000.pt" \
  --trials 10 --start-seed 101 --workers "$DANCE_20K_NEXT_WORKERS" \
  --output-dir "$DANCE_20K_NEXT_OUTPUT" "${DANCE_20K_NEXT_FLAGS[@]}"
python scripts/plot_reward_bars.py --input-dir "$DANCE_20K_NEXT_OUTPUT"
python scripts/plot_completion_rate.py --input-dir "$DANCE_20K_NEXT_OUTPUT"
printf '\nResults and PNG/PDF plots: %s\n' "$DANCE_20K_NEXT_OUTPUT"
