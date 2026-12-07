#!/usr/bin/env bash
# Evaluate a trained G1 PPO checkpoint against its own local dance reference.
set -eo pipefail
DANCE_TEST_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo 'Usage: bash scripts/test_mujoco_trained_dance.sh current_pipeline|omni [--checkpoint PATH] [--headless] [eval options]' >&2
  exit 2
fi
DANCE_TEST_VARIANT="$1"
shift
case "$DANCE_TEST_VARIANT" in
  current_pipeline) DANCE_TEST_REFERENCE=current_pipeline ;;
  omni) DANCE_TEST_REFERENCE=omni_original ;;
  *) echo 'Expected current_pipeline or omni.' >&2; exit 2 ;;
esac
DANCE_TEST_HEADLESS=False
DANCE_TEST_CHECKPOINT="$DANCE_TEST_ROOT/src/holosoma/holosoma/$DANCE_TEST_VARIANT/model_07999.pt"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) DANCE_TEST_HEADLESS=True; shift ;;
    --checkpoint)
      if [[ $# -lt 2 || "$2" == --* || -z "$2" ]]; then
        echo '--checkpoint requires a checkpoint path.' >&2
        exit 2
      fi
      DANCE_TEST_CHECKPOINT="$2"
      shift 2
      ;;
    *) break ;;
  esac
done
# Resolve relative user paths before changing the working directory.
if [[ "$DANCE_TEST_CHECKPOINT" != /* ]]; then
  DANCE_TEST_CHECKPOINT="$PWD/$DANCE_TEST_CHECKPOINT"
fi
DANCE_TEST_MOTIONS="$DANCE_TEST_ROOT/converted_results/dance1_subject1_3945/$DANCE_TEST_REFERENCE"
for DANCE_TEST_FILE in "$DANCE_TEST_CHECKPOINT" "$DANCE_TEST_MOTIONS/dance1_subject1.npz"; do
  if [[ ! -f "$DANCE_TEST_FILE" ]]; then
    echo "Missing file: $DANCE_TEST_FILE" >&2
    exit 1
  fi
done
cd "$DANCE_TEST_ROOT"
source scripts/source_mujoco_setup.sh
set -u
printf 'Testing G1 policy: %s\nReference motion: %s\n' "$DANCE_TEST_CHECKPOINT" "$DANCE_TEST_MOTIONS"
# Classic MuJoCo with one environment; run the policy on CPU for local viewing.
# Modal-only motion paths are overridden. Evaluation starts at frame zero.
# Allow the full 131.5 s dance, rather than the simulator preset's 20 s timeout.
exec env CUDA_VISIBLE_DEVICES='' python src/holosoma/holosoma/eval_agent.py \
  --checkpoint "$DANCE_TEST_CHECKPOINT" \
  simulator:mujoco logger:disabled \
  --training.headless "$DANCE_TEST_HEADLESS" \
  --training.num-envs 1 \
  --training.export-onnx False \
  --training.seed 1 \
  --training.name "mujoco-dance1-subject1-$DANCE_TEST_VARIANT" \
  --simulator.config.sim.max-episode-length-s 140 \
  --randomization.ignore-unsupported True \
  --command.setup-terms.motion-command.params.motion-config.motion-dir "$DANCE_TEST_MOTIONS" \
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 0 \
  "$@"
