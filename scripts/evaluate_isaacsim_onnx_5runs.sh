#!/usr/bin/env bash
set -eo pipefail
ISAAC_ONNX_EVAL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ISAAC_ONNX_EVAL_ROOT"
source scripts/source_isaacsim_setup.sh
exec python scripts/evaluate_isaacsim_onnx.py "$@"
