#!/usr/bin/env bash
set -eo pipefail
[[ $# -ge 3 ]] || { echo "Usage: $0 lafan|smplx DATA_DIR NAME [extra args]" >&2; exit 2; }
BUNDLE_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
FORMAT="$1"
DATA_DIR="$(realpath "$2")"
NAME="$3"
shift 3
case "$FORMAT" in lafan|smplx) ;; *) echo "Use lafan or smplx" >&2; exit 2;; esac
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
cd "$BUNDLE_ROOT/src/holosoma_retargeting/holosoma_retargeting"
exec python examples/robot_retarget_omni_height_10mm_multiseed.py \
 --task-type robot_only --robot g1 --data-format "$FORMAT" \
 --data-path "$DATA_DIR" --task-name "$NAME" --save-dir "outputs/g1/$NAME" \
 --task-config.ground-range -10 10 --retargeter.foot-sticking-tolerance 0.001 \
 --retargeter.balance.fps 30 --retargeter.balance.ik-swing-weight 300 \
 --retargeter.balance.max-iterations 10 --double-support.max-attempts 10 \
 --forward-center.center-weight 0 --forward-center.preferred-max-shift 0.60 \
 --forward-center.angular-fallback --smooth-leg.feasibility-restoration \
 --smooth-leg.lead-frames 10 "$@"
