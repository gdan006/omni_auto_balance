"""Opt-in multiseed executor: latch achieved XY at touchdown until liftoff."""
import numpy as np

from holosoma_retargeting.src.balance import BalanceRefinementError
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.touchdown_anchor import TOUCHDOWN_XY_FK_PRECISION


def audit_touchdown_anchors(metadata):
    sides = metadata['balance_foot_sides']
    feet = metadata['balance_feet_after']
    anchors = metadata['balance_anchor_positions']
    starts = metadata['balance_anchor_phase_starts']
    hard = metadata['balance_touchdown_xy_hard_sides']
    captured = metadata['balance_touchdown_xy_latched']
    centers = np.stack([feet[:, sides == side].mean(axis=1) for side in (0, 1)], axis=1)
    maximum_error = 0.
    maximum_step = 0.
    for side in (0, 1):
        latched = (starts[:, side] >= 0) & (hard[:, side] | captured[:, side])
        for phase in np.unique(starts[latched, side]):
            ids = np.flatnonzero((starts[:, side] == phase) & latched)
            phase_anchors = anchors[ids, side, :2]
            if not np.isfinite(phase_anchors).all() or not np.all(phase_anchors == phase_anchors[:1]):
                raise ValueError(f'Touchdown anchor changed within stance: side={side}, phase={phase}')
        errors = np.abs(centers[hard[:, side], side, :2] - anchors[hard[:, side], side, :2])
        if errors.size:
            maximum_error = max(maximum_error, float(errors.max()))
        same = hard[1:, side] & latched[:-1] & (starts[1:, side] == starts[:-1, side])
        if same.any():
            maximum_step = max(maximum_step, float(np.linalg.norm(np.diff(centers[:, side, :2], axis=0)[same], axis=1).max()))
    if maximum_error > TOUCHDOWN_XY_FK_PRECISION:
        raise ValueError(f'Planted foot moved from achieved touchdown XY by {maximum_error:g} m')
    return dict(balance_touchdown_xy_max_error=maximum_error, balance_touchdown_xy_max_step=maximum_step,
                balance_touchdown_xy_precision=TOUCHDOWN_XY_FK_PRECISION)


class FixedTouchdownXYRetargeter(OmniHeight10mmMultiSeedRetargeter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_touchdown_xy = True

    def _smooth_leg_pass(self, *args, **kwargs):
        output, metadata = super()._smooth_leg_pass(*args, **kwargs)
        metadata.setdefault('balance_foot_sides', self._rate_sides.copy())
        try:
            metadata.update(audit_touchdown_anchors(metadata))
        except ValueError as exc:
            raise BalanceRefinementError(f'Fixed touchdown XY audit failed: {exc}', dict(metadata, qpos=output)) from exc
        return output, metadata
