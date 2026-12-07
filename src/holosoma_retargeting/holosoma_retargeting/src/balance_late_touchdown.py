"""Plan during the last swing frames; apply foot IK only at touchdown-1."""

import numpy as np


def next_touchdown(schedule, frame):
    return min(((p.start, j) for j, p in enumerate(schedule.phases) if p.start > frame), default=None)


def search_window(schedule, frame, window):
    """Only the nearest touchdown, while its foot is swinging, in [td-N, td-1]."""
    upcoming = next_touchdown(schedule, frame)
    if upcoming is None:
        return None
    touchdown, index = upcoming
    side = schedule.phases[index].side
    if touchdown - frame > window or schedule.contacts[frame, side]:
        return None
    return upcoming


def execution_sides(schedule, planned, frame):
    sides = np.zeros(2, dtype=bool)
    for side in (0, 1):
        active = schedule.phase_ids[frame, side]
        sides[side] = active >= 0 and planned[active]
    upcoming = next_touchdown(schedule, frame)
    if upcoming is not None:
        touchdown, index = upcoming
        side = schedule.phases[index].side
        if touchdown == frame + 1 and not schedule.contacts[frame, side] and planned[index]:
            sides[side] = True
    return sides


def candidate_template(schedule, frame, phase_index, targets, nominal_feet, actual_feet):  # noqa: PLR0917
    """Affine XY template: ordinary swing, direct pre-touchdown correction, stance.

    This is a plan, not future IK. Velocity constraints must include the late
    transition explicitly rather than relying on an unexecuted smooth swing.
    """
    phase = schedule.phases[phase_index]
    if next_touchdown(schedule, frame) != (phase.start, phase_index):
        raise ValueError("Only the next future touchdown may be planned")
    if schedule.contacts[frame, phase.side]:
        raise ValueError("Late touchdown planning requires a swinging foot")
    zero = targets.copy()
    coefficient = np.zeros(len(targets))
    mask = schedule.sides == phase.side
    pre = phase.start - 1
    zero[frame : phase.start, mask] = nominal_feet[frame : phase.start, mask]
    zero[frame, mask] = actual_feet[mask]
    # Preserve the ordinary swing height until actual contact. Only XY changes
    # at td-1; full XYZ/orientation template is anchored from td through liftoff.
    zero[pre, mask, :2] = phase.points[:, :2]
    zero[phase.start : phase.end + 1, mask] = phase.points
    coefficient[pre : phase.end + 1] = 1
    for side in (0, 1):
        active = schedule.phase_ids[frame, side]
        if active >= 0:
            stop = schedule.phases[active].end + 1
            zero[frame:stop, schedule.sides == side] = actual_feet[schedule.sides == side]
    return zero, coefficient
