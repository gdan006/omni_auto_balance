#!/usr/bin/env bash
set -eo pipefail
[[ $# -ge 2 ]] || { echo "Usage: $0 g1|r1 OUTPUT_NPZ" >&2; exit 2; }
BUNDLE_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
ROBOT="$1"
MOTION="$(realpath "$2")"
shift 2
case "$ROBOT" in
 g1) MODEL="models/g1/g1_29dof";;
 r1) MODEL="models/r1/r1_26dof_balance";;
 *) echo "Use g1 or r1" >&2; exit 2;;
esac
[[ -s "$MOTION" ]] || { echo "Missing or empty motion" >&2; exit 1; }
cd "$BUNDLE_ROOT/src/holosoma_retargeting/holosoma_retargeting"
exec python viser_player.py --qpos-npz "$MOTION" \
 --robot-urdf "$MODEL.urdf" --robot-xml "$MODEL.xml" \
 --no-assume-object-in-qpos --show-motion-annotations --show-foot-placements --loop "$@"
