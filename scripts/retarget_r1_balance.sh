#!/usr/bin/env bash
set -eo pipefail
[[ $# -ge 3 ]] || { echo "Usage: $0 LAFAN_DIR NAME FRAMES [extra args]" >&2; exit 2; }
BUNDLE_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
DATA_DIR="$(realpath "$1")"
NAME="$2"
FRAMES="$3"
shift 3
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$FRAMES" =~ ^[1-9][0-9]*$ ]] || exit 2
cd "$BUNDLE_ROOT/src/holosoma_retargeting/holosoma_retargeting"
exec python examples/robot_retarget_r1_uniform_balance.py \
 --data-path "$DATA_DIR" --task-name "$NAME" --frames "$FRAMES" \
 --save-dir "outputs/r1/$NAME" --task-config.ground-range -10 10 \
 --retargeter.foot-sticking-tolerance 0.001 --retargeter.smooth-weight 0.8 \
 --retargeter.balance.ik-swing-weight 300 --retargeter.balance.max-iterations 10 \
 --double-support.max-attempts 10 --forward-center.center-weight 0 \
 --forward-center.preferred-max-shift 0.60 --forward-center.angular-fallback \
 --smooth-leg.feasibility-restoration --smooth-leg.lead-frames 10 "$@"
