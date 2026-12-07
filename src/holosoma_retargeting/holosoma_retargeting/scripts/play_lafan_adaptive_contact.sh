#!/usr/bin/env bash
set -euo pipefail
ADAPTIVE_CONTACT_PLAYER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ADAPTIVE_CONTACT_PLAYER_DIR/.."
ADAPTIVE_CONTACT_PLAYER_MOTION=dance2_subject1
ADAPTIVE_CONTACT_PLAYER_FRAMES=2000
if [[ $# -gt 0 && "$1" != --* ]]; then ADAPTIVE_CONTACT_PLAYER_MOTION="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then ADAPTIVE_CONTACT_PLAYER_FRAMES="$1"; shift; fi
if [[ ! "$ADAPTIVE_CONTACT_PLAYER_MOTION" =~ ^[a-zA-Z0-9_]+$ || ! "$ADAPTIVE_CONTACT_PLAYER_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a LAFAN motion name and a positive frame count.' >&2
  exit 2
fi
ADAPTIVE_CONTACT_PLAYER_TASK="${ADAPTIVE_CONTACT_PLAYER_MOTION}_adaptive_contact_f0_n${ADAPTIVE_CONTACT_PLAYER_FRAMES}"
ADAPTIVE_CONTACT_PLAYER_OUTPUT="demo_results/g1/lafan_adaptive_contact/$ADAPTIVE_CONTACT_PLAYER_TASK"
ADAPTIVE_CONTACT_PLAYER_RESULT="$ADAPTIVE_CONTACT_PLAYER_OUTPUT/$ADAPTIVE_CONTACT_PLAYER_TASK.npz"
ADAPTIVE_CONTACT_PLAYER_BASELINE="$ADAPTIVE_CONTACT_PLAYER_OUTPUT/${ADAPTIVE_CONTACT_PLAYER_TASK}_before_balance.npz"
if [[ ! -f "$ADAPTIVE_CONTACT_PLAYER_RESULT" || ! -f "$ADAPTIVE_CONTACT_PLAYER_BASELINE" ]]; then
  echo "Missing result or nominal checkpoint. Run: bash scripts/test_lafan_adaptive_contact.sh $ADAPTIVE_CONTACT_PLAYER_MOTION $ADAPTIVE_CONTACT_PLAYER_FRAMES" >&2
  exit 1
fi
exec python viser_player.py --qpos-npz "$ADAPTIVE_CONTACT_PLAYER_RESULT" \
  --original-qpos-npz "$ADAPTIVE_CONTACT_PLAYER_BASELINE" --no-assume-object-in-qpos \
  --loop --show-motion-annotations --show-foot-placements --support-contact-mode omni "$@"
