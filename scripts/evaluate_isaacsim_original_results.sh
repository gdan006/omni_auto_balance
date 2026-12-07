#!/usr/bin/env bash
set -eo pipefail
ORIGINAL_EVAL_RESULTS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ORIGINAL_EVAL_RESULTS_ROOT"
source scripts/source_isaacsim_setup.sh
exec python scripts/evaluate_isaacsim_original_results.py "$@"
