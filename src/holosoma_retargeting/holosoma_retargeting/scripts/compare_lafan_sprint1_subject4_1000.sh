#!/usr/bin/env bash
# Export frame-wise CoM/XCoM distance to each motion's own both-feet projected hull.
set -euo pipefail
SPRINT_1000_PLOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SPRINT_1000_PLOT_DIR/.."
for SPRINT_1000_QUANTITY in com xcom; do
  python scripts/compare_xcom_hull.py \
    --omni demo_results/g1/lafan_omni_original/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz \
    --proposed demo_results/g1/lafan_socp_best_feasible/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz \
    --quantity "$SPRINT_1000_QUANTITY" --support-mode both_projected \
    --output-dir demo_results/g1/sprint1_subject4_1000_comparison "$@"
done
