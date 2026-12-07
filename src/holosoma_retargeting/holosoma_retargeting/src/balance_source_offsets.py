"""Add an absolute ramp to immutable human targets BEFORE the single Omni solve."""

import numpy as np


def source_anchor_error(feet, sides, target):
    """Same nonlinear stance-centre/sole-height and landing-height acceptance check."""
    error = 0.0
    for side in (0, 1):
        mask = sides == side
        if target.contacts[side]:
            if getattr(target, "stance_center_xy_only", False):
                error = max(error, float(np.max(np.abs(
                    feet[mask, :2].mean(axis=0) - target.feet[mask, :2].mean(axis=0)
                ))))
            else:
                error = max(
                    error,
                    float(np.max(np.abs(feet[mask].mean(axis=0) - target.feet[mask].mean(axis=0)))),
                    float(np.max(np.abs(feet[mask, 2] - target.feet[mask, 2]))),
                )
        if target.landing_z_sides is not None and target.landing_z_sides[side]:
            error = max(error, float(np.max(np.abs(feet[mask, 2] - target.feet[mask, 2]))))
    return error


def graded_source_offsets(names, swing_side, displacement, stance, stance_ratio):
    offsets = np.zeros((len(names), 3))
    for i, name in enumerate(names):
        value = name.lower()
        side = 0 if value.startswith(("l_", "left")) else 1 if value.startswith(("r_", "right")) else -1
        if side < 0:
            continue
        weight = (
            1.0
            if ("toe" in value)
            else 0.8
            if ("ankle" in value or "foot" in value)
            else 0.35
            if ("knee" in value or value in ("leftleg", "rightleg"))
            else 0.0
        )
        if side == swing_side:
            offsets[i, :2] = weight * displacement
        elif stance[side]:
            offsets[i, :2] = stance_ratio * 4 * weight * (1 - weight) * displacement
    return offsets


def hold_planted_source_offsets(offsets, names, side, displacement):
    """Keep a planted target translated, retaining the source ankle-to-toe direction."""
    result = offsets.copy()
    for i, name in enumerate(names):
        value = name.lower()
        if not value.startswith(("l_", "left") if side == 0 else ("r_", "right")):
            continue
        if "toe" in value or "ankle" in value or "foot" in value:
            # Translate both landmarks equally: never introduce a yaw target.
            result[i, :2] = displacement
        elif "knee" in value or value in ("leftleg", "rightleg"):
            result[i, :2] += 0.35 * displacement
    return result
