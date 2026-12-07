"""Immutable achieved touchdown anchors; no joint, yaw or planned-position lock."""
import numpy as np

# Nonlinear FK acceptance precision, not a planner displacement allowance.
TOUCHDOWN_XY_FK_PRECISION = 1e-3  # Accept up to 1 mm per XY coordinate against the fixed anchor.


class TouchdownAnchors:
    def __init__(self):
        self.points = {}
        self.starts = {}
        self.pending = set()
        self.last_requested = np.zeros(2, dtype=bool)

    def release_lifted(self, requested):
        for side in (0, 1):
            if not requested[side]:
                self.points.pop(side, None)
                self.starts.pop(side, None)
                if self.last_requested[side]:
                    self.pending.discard(side)
        self.last_requested = np.asarray(requested, dtype=bool).copy()

    def arm_swing(self, side, requested, corrected):
        if not requested and corrected:
            self.pending.add(side)

    def observe(self, side, frame, actual_points, requested, confirmed):
        if not requested:
            self.points.pop(side, None)
            self.starts.pop(side, None)
        elif frame > 0 and confirmed and side in self.pending and side not in self.points:
            # Capture ACTUAL accepted FK, including its landing error, once.
            self.points[side] = np.asarray(actual_points).copy()
            self.starts[side] = frame
            self.pending.discard(side)
        # A transient loss of a ground witness never re-latches a planted foot.
        # The executor still validates contact and must not accept loss of support.


def touchdown_xy_error(feet, sides, target):
    maximum = 0.
    exact = getattr(target, "exact_stance_center_sides", None)
    contacts = target.contacts if exact is None else target.contacts & exact
    for side in np.flatnonzero(contacts):
        mask = sides == side
        error = feet[mask, :2].mean(axis=0) - target.feet[mask, :2].mean(axis=0)
        maximum = max(maximum, float(np.max(np.abs(error))))
    return maximum
