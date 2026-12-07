#!/usr/bin/env bash
# Source from the dance test/player launchers after entering the package root.
resolve_dance_motion() {
  local requested="${1:-}" frames="${2:-full}" slot
  case "$requested" in
    xexe) DANCE_NAME=xexe; slot=1 ;;
    pokemon_plus) DANCE_NAME=pokemon_plus; slot=2 ;;
    doremon) DANCE_NAME=doremon; slot=3 ;;
    r1nhayngan_3) DANCE_NAME=r1nhayngan_3; slot=4 ;;
    moonwalk_meta) DANCE_NAME=moonwalk_meta; slot=5 ;;
    moonwalk_goc) DANCE_NAME=moonwalk_goc; slot=6 ;;
    roll_xexe) DANCE_NAME=roll_xexe; slot=7 ;;
    *)
      echo 'Choose: xexe | pokemon_plus | doremon | r1nhayngan_3 | moonwalk_meta | moonwalk_goc | roll_xexe' >&2
      return 2 ;;
  esac
  DANCE_LIMIT=0
  DANCE_TASK="$DANCE_NAME"
  if [[ "$frames" != full && "$frames" != 0 ]]; then
    if [[ ! "$frames" =~ ^[1-9][0-9]*$ || "$frames" == 1 ]]; then
      echo 'Frame count must be full, 0 (full), or an integer >= 2.' >&2
      return 2
    fi
    DANCE_LIMIT="$frames"
    DANCE_TASK="${DANCE_NAME}_f0_n${frames}"
  fi
  local -a candidates=()
  local candidate
  for candidate in dance/slot_"$slot"_*/*.npz; do
    [[ ! -f "$candidate" ]] || candidates+=("$candidate")
  done
  if [[ ${#candidates[@]} != 1 ]]; then
    echo "Expected exactly one source NPZ for dance slot $slot; found ${#candidates[@]}." >&2
    return 1
  fi
  DANCE_INPUT="${candidates[0]}"
  DANCE_OUTPUT="demo_results/g1/dance_smooth_legs/$DANCE_TASK"
}
