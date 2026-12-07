#!/usr/bin/env bash
# Replay the collection's existing G1 29-DOF motions, one clip at a time.
set -eo pipefail
KUNGFU_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KUNGFU_DATA="$KUNGFU_ROOT/kungfu_athlete-20261203T155538Z-1-003/kungfu_athlete/collection_g129dof"
KUNGFU_GROUP="${1:-jump}"
KUNGFU_ID="${2:-list}"
KUNGFU_VERSION="${3:-original}"
case "$KUNGFU_GROUP" in
  jump) KUNGFU_ORG=kongfu_jump; KUNGFU_SMOOTH=kongfu_jump_smoothed ;;
  ground) KUNGFU_ORG=kungfu_ground; KUNGFU_SMOOTH=ground_smoothed ;;
  *) echo 'Usage: bash scripts/play_kungfu_athlete.sh jump|ground ID|list [original|smooth|mj]' >&2; exit 2 ;;
esac
case "$KUNGFU_VERSION" in
  original) KUNGFU_FOLDER="$KUNGFU_DATA/org/$KUNGFU_ORG" ;;
  smooth) KUNGFU_FOLDER="$KUNGFU_DATA/org_smoothed/$KUNGFU_SMOOTH" ;;
  mj) KUNGFU_FOLDER="$KUNGFU_DATA/org_smoothed_mj" ;;
  *) echo 'Expected original, smooth or mj' >&2; exit 2 ;;
esac
if [[ "$KUNGFU_ID" == list ]]; then
  find "$KUNGFU_FOLDER" -type f -name '*.npz' -printf '%f\n' | sort -V
  exit 0
fi
if [[ ! "$KUNGFU_ID" =~ ^[0-9]+$ ]]; then echo 'Expected a numeric clip ID' >&2; exit 2; fi
mapfile -t KUNGFU_FILES < <(find "$KUNGFU_FOLDER" -type f -name "$KUNGFU_ID.npz")
if [[ ${#KUNGFU_FILES[@]} != 1 ]]; then echo "Expected one clip for ID $KUNGFU_ID; found ${#KUNGFU_FILES[@]}. Use list." >&2; exit 1; fi
if [[ "${4:-}" == --check-only ]]; then echo "${KUNGFU_FILES[0]}"; exit 0; fi
cd "$KUNGFU_ROOT/src/holosoma_retargeting/holosoma_retargeting"
exec python viser_player.py --qpos-npz "${KUNGFU_FILES[0]}" \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos --no-show-motion-annotations --loop
