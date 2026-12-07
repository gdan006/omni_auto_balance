"""Separate adaptive variant: original Omni schedule AND sole clearance <= 20 mm."""

from dataclasses import dataclass, replace

import numpy as np

from holosoma_retargeting.src.balance import BalanceRefinementError, outside_support, sole_polygon
from holosoma_retargeting.src.balance_adaptive_contact import AdaptiveContactConfig, AdaptiveContactRetargeter


@dataclass(frozen=True)
class OmniHeightConfig:
    maximum_clearance: float = .020

    def __post_init__(self):
        if not np.isfinite(self.maximum_clearance) or self.maximum_clearance <= 0:
            raise ValueError("Sole height threshold must be finite and positive")


def height_limited_contacts(feet, requested, sides, radii, ground, maximum_clearance):
    """Use the lowest sole sphere SURFACE of each foot, not the ankle/body origin."""
    clearance = np.asarray(feet)[..., 2] - np.asarray(radii) - ground
    lowest = np.stack([clearance[..., sides == side].min(axis=-1) for side in (0, 1)], axis=-1)
    return np.asarray(requested, dtype=bool) & np.isfinite(lowest) & (lowest <= maximum_clearance + 1e-12)


class OmniHeightRetargeter(AdaptiveContactRetargeter):
    def __init__(self, *args, omni_height=None, **kwargs):
        self.omni_height = omni_height or OmniHeightConfig()
        kwargs["adaptive_contact"] = replace(kwargs.get("adaptive_contact") or AdaptiveContactConfig(),
                                             contact_mode="omni")
        super().__init__(*args, **kwargs)

    def _configuration_kinematic_violation(self, q, frame_idx, foot_sticking=None):
        violation = super()._configuration_kinematic_violation(q, frame_idx, foot_sticking)
        if not np.isfinite(violation):
            return violation
        # Retain Omni's linearized 1 mm inequality in solve_single_iteration.
        # Remove only the additional nonlinear FK rejection for penetration.
        self._last_fk_non_penetration_excess = self._last_kinematic_residuals.pop("non_penetration", 0.)
        self._last_kinematic_constraint_keys.pop("non_penetration", None)
        return max(self._last_kinematic_residuals.values(), default=0.)

    def _height_contacts(self, feet, requested):
        return height_limited_contacts(feet, requested, self._rate_sides,
                                       self._balance_kinematics.marker_heights, self.balance.ground_height,
                                       self.omni_height.maximum_clearance)

    def _estimate_contacts(self, source, toes, feet, sides, fps, ground, cfg):
        result, info = super()._estimate_contacts(source, toes, feet, sides, fps, ground, cfg)
        return self._height_contacts(feet, result), info

    def _current_support_contacts(self, feet, requested):
        return self._height_contacts(feet, requested)

    def _save_hull(self, metadata):
        feet = metadata["balance_feet_after"]
        contacts = self._height_contacts(feet, self._rate_source_contacts[:len(feet)])
        distances = np.full(len(feet), np.nan)
        for frame in np.flatnonzero(contacts.any(axis=1)):
            try:
                polygon = sole_polygon(feet[frame, contacts[frame, self._rate_sides]], 0.)
                distances[frame] = outside_support(metadata["balance_com"][frame, :2], polygon)
            except ValueError:
                pass
        metadata.update(balance_hull_contacts=contacts, balance_hull_contact_mode="omni_source_height",
                        balance_fk_non_penetration_rejection=False,
                        balance_hull_maximum_clearance=self.omni_height.maximum_clearance,
                        balance_current_support_distances=distances,
                        balance_com_hull_ds_distances=np.where(contacts.all(axis=1), distances, np.nan))

    def _smooth_leg_pass(self, *args, **kwargs):
        try:
            output, metadata = super()._smooth_leg_pass(*args, **kwargs)
        except BalanceRefinementError as exc:
            self._save_hull(exc.diagnostics)
            raise
        self._save_hull(metadata)
        return output, metadata
