"""Opt-in balance executor: adaptive seeds, soft corrections, physical rate limits.

The original Omni stage and the SOCP foot-placement planner are unchanged.
"""

import logging
from dataclasses import dataclass, replace
from typing import Literal

import cvxpy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from holosoma_retargeting.src.balance import BalanceRefinementError, outside_support, sole_polygon
from holosoma_retargeting.src.balance_contact_transition import confirmed_contacts
from holosoma_retargeting.src.balance_contact_velocity import (
    ContactVelocityRetargeter,
    RateLegTarget,
    height_gated_contacts,
)
from holosoma_retargeting.src.balance_persistent_anchors import PersistentAnchorRetargeter
from holosoma_retargeting.src.balance_smooth_leg_trajectory import SmoothLegConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdaptiveContactConfig:
    contact_mode: Literal["omni", "ground_confirmed"] = "omni"
    """Hull/planning use Omni's supplied schedule; IK anchors still require actual ground contact."""
    source_horizontal_speed: float = .01
    """Only in ground_confirmed mode: source XY threshold in m/s."""
    foot_velocity_margin: float = .75
    """Maximum actual marker speed = original Omni speed + this margin, m/s."""
    joint_correction_weight: float = .5
    base_correction_weight: float = 1.
    angular_correction_weight: float = .5
    seed_alphas: tuple[float, ...] = (1., .5, .25, 0.)

    def __post_init__(self):
        if self.contact_mode not in ("omni", "ground_confirmed"):
            raise ValueError("Unknown adaptive contact mode")
        values = [self.source_horizontal_speed, self.foot_velocity_margin,
                  self.joint_correction_weight, self.base_correction_weight, self.angular_correction_weight]
        if not np.isfinite(values).all() or min(values[:2]) <= 0 or min(values[2:]) < 0:
            raise ValueError("Adaptive thresholds must be positive and weights nonnegative, all finite")
        alphas = np.asarray(self.seed_alphas)
        if (alphas.ndim != 1 or len(alphas) < 2 or not np.isfinite(alphas).all()
                or alphas[0] != 1 or alphas[-1] != 0 or np.any(np.diff(alphas) >= 0)):
            raise ValueError("Seed alphas must decrease strictly from 1 to 0")


def blend_seed(previous, reference, alpha):
    """Scale the original increment; interpolate root orientation on SO(3)."""
    seed = previous + alpha * (reference - previous)
    old = Rotation.from_quat(previous[[4, 5, 6, 3]])
    new = Rotation.from_quat(reference[[4, 5, 6, 3]])
    quat = (old * Rotation.from_rotvec(alpha * (old.inv() * new).as_rotvec())).as_quat()
    seed[3:7] = quat[[3, 0, 1, 2]]
    return seed


@dataclass
class AdaptiveLegTarget(RateLegTarget):
    def costs(self, current):
        r = self.retargeter
        cfg = r.adaptive_contact
        reference = r._rate_reference(r._rate_previous, self.frame)
        if reference[3:7] @ r._rate_previous[3:7] < 0:
            reference[3:7] *= -1
        # q_a_indices == arange(nq), checked by the parent constructor.
        # Scaling by the existing correction thresholds makes weights dimensionless.
        dt = 1 / r.balance.fps
        return self.temporal.costs(current) + [
            cfg.joint_correction_weight * cp.sum_squares(
                (current[r._rate_joint_indices] - reference[r._rate_joint_indices])
                / (r.contact_velocity.joint_correction_speed * dt)),
            cfg.base_correction_weight * cp.sum_squares(
                (current[:3] - reference[:3]) / (r.contact_velocity.base_correction_speed * dt)),
            cfg.angular_correction_weight * cp.sum_squares(
                (current[3:7] - reference[3:7]) / (r.contact_velocity.angular_correction_speed * dt / 2)),
        ]


class AdaptiveContactRetargeter(ContactVelocityRetargeter):
    """Separate executor; no hard correction boxes or per-marker stance yaw locks."""

    def __init__(self, *args, adaptive_contact=None, **kwargs):
        self.adaptive_contact = adaptive_contact or AdaptiveContactConfig()
        kwargs["smooth_leg"] = replace(kwargs.get("smooth_leg") or SmoothLegConfig(), minimum_support_length=0.)
        self._execution_stance_xy_only = True
        self._adaptive_seed_log = []
        self._adaptive_solve_count = 0
        super().__init__(*args, **kwargs)

    def _estimate_contacts(self, source, toes, feet, sides, fps, ground, cfg):
        velocity = np.zeros(source.shape)
        if len(source) > 1:
            velocity[1:] = np.linalg.norm(np.diff(toes[..., :2], axis=0), axis=-1) * fps
            velocity[0] = velocity[1]
        if self.adaptive_contact.contact_mode == "omni":
            # The caller already ran Omni's detector (XY displacement <= .01
            # per frame). Do not convert its threshold to m/s or re-filter it.
            result = np.asarray(source, dtype=bool).copy()
            info = dict(source_floor=float(np.quantile(toes[..., 2], .01)),
                        nominal_sole_min_z=np.stack([feet[:, sides == side, 2].min(axis=1)
                                                    for side in (0, 1)], axis=1))
        else:
            result, info = height_gated_contacts(
                source & (velocity <= self.adaptive_contact.source_horizontal_speed),
                toes, feet, sides, fps, ground, cfg,
            )
        info["source_horizontal_speed"] = velocity
        return result, info

    def _current_support_contacts(self, feet, requested):
        if self.adaptive_contact.contact_mode == "omni":
            return np.asarray(requested, dtype=bool).copy()
        return super()._current_support_contacts(feet, requested)

    def _additional_pose_violation(self, pose, previous, frame):
        # Hull membership is a schedule estimate. Never use that estimate as
        # proof that an IK anchor has reached the ground.
        if not self._rate_active or frame == 0:
            return 0.
        errors = self._rate_errors(pose, previous, frame)
        if not np.isfinite(list(errors.values())).all():
            return np.inf
        hard = getattr(self, "_execution_hard", np.zeros(2, dtype=bool))
        if hard.any():
            _, feet = self._balance_kinematics.forward(pose)
            actual, _ = confirmed_contacts(feet, hard, self._rate_sides, self.balance.ground_height,
                                           self._balance_kinematics.marker_heights,
                                           self.contact_velocity.touch_tolerance, self.penetration_tolerance)
            if np.any(hard & ~actual):
                return np.inf
        return max(0., max(errors.values()) - 1e-6) / 1e-6

    def _leg_target_factory(self, frame, temporal):
        return AdaptiveLegTarget(temporal, self, frame)

    def solve_single_iteration(self, *args, **kwargs):
        if self._rate_active:
            self._adaptive_solve_count += 1
        return super().solve_single_iteration(*args, **kwargs)

    def iterate(self, *args, **kwargs):
        if not self._rate_active:
            return super().iterate(*args, **kwargs)
        # The final executor passes keyword arguments. Keep this explicit rather
        # than silently applying the old parent's unbounded increment seed.
        if args:
            raise ValueError("Adaptive current-frame IK requires keyword arguments")
        previous = kwargs["q_t_last"]
        self._rate_previous = previous
        frame = kwargs.get("frame_idx", 0)
        reference = self._rate_reference(previous, frame)
        if previous[3:7] @ reference[3:7] < 0:
            reference[3:7] *= -1
        budget = kwargs.get("n_iter", 10)
        self._adaptive_solve_count = 0
        last_error = None
        for alpha in self.adaptive_contact.seed_alphas:
            seed = blend_seed(previous, reference, alpha)
            joint = self._rate_joint_indices
            scalar_ok = (np.all(seed[joint] >= self.q_a_lb[joint] - 1e-9)
                         and np.all(seed[joint] <= self.q_a_ub[joint] + 1e-9)
                         and np.all(np.abs(seed[joint] - previous[joint])
                                    <= self._rate_joint_limits / self.balance.fps + 1e-9))
            if not scalar_ok:
                self._adaptive_seed_log.append((frame, alpha, "outside_joint_limits_or_speed"))
                continue
            remaining = budget - self._adaptive_solve_count
            if remaining <= 0:
                break
            attempt = dict(kwargs, q_n=seed, n_iter=remaining)
            LOGGER.info("Adaptive IK frame=%d seed_alpha=%g remaining_iterations=%d", frame, alpha, remaining)
            try:
                result = PersistentAnchorRetargeter.iterate(self, **attempt)
                self._adaptive_seed_log.append((frame, alpha, "accepted"))
                return result
            except (RuntimeError, cp.error.SolverError) as exc:
                last_error = exc
                self._adaptive_seed_log.append((frame, alpha, "IK_rejected"))
        raise RuntimeError(f"Adaptive IK exhausted {budget} iterations/seeds at frame {frame}: {last_error}")

    def _foot_step_limits(self, frame):
        nominal = self._rate_nominal_feet
        return (np.linalg.norm(nominal[frame] - nominal[max(0, frame - 1)], axis=1)
                + self.adaptive_contact.foot_velocity_margin / self.balance.fps)

    def _rate_constraints(self, frame, q, dqa):
        current = q + dqa
        previous = self._rate_previous
        joint = self._rate_joint_indices
        constraints = [cp.abs(current[joint] - previous[joint]) <= self._rate_joint_limits / self.balance.fps]
        jacobians, positions, _ = self._calc_manipulator_jacobians(q, links=self.foot_links, obj_frame=False)
        _, previous_feet = self._balance_kinematics.forward(previous)
        steps = self._foot_step_limits(frame)
        for marker, name in enumerate(self.foot_links):
            # Actual XYZ marker travel, not travel relative to a moving Omni reference.
            constraints.append(cp.norm(positions[name] + jacobians[name] @ dqa - previous_feet[marker])
                               <= .98 * steps[marker])
        for marker in getattr(self, "_execution_ground_markers", []):
            name = list(self.foot_links)[marker]
            predicted = positions[name][2] + jacobians[name][2] @ dqa
            plane = self.balance.ground_height + self._balance_kinematics.marker_heights[marker]
            constraints += [predicted >= plane - self.penetration_tolerance,
                            predicted <= plane + self.contact_velocity.touch_tolerance * .9]
        return constraints

    def _rate_errors(self, pose, previous, frame):
        """Only HARD residuals; softened correction penalties never reject a pose."""
        joint = self._rate_joint_indices
        _, feet = self._balance_kinematics.forward(pose)
        _, previous_feet = self._balance_kinematics.forward(previous)
        excess = np.linalg.norm(feet - previous_feet, axis=1) - self._foot_step_limits(frame)
        ground = 0.
        for marker in getattr(self, "_execution_ground_markers", []) if self._rate_active else []:
            z = feet[marker, 2] - self._balance_kinematics.marker_heights[marker] - self.balance.ground_height
            ground = max(ground, -self.penetration_tolerance - z, z - self.contact_velocity.touch_tolerance)
        return dict(
            joint_velocity=float(np.max(np.abs(pose[joint] - previous[joint])
                                        - self._rate_joint_limits / self.balance.fps)),
            left_foot_velocity=float(excess[self._rate_sides == 0].max()),
            right_foot_velocity=float(excess[self._rate_sides == 1].max()),
            joint_position=float(max(0., np.max(self.q_a_lb[joint] - pose[joint]),
                                     np.max(pose[joint] - self.q_a_ub[joint]))),
            ground_witness=float(ground),
        )

    def _smooth_leg_pass(self, *args, **kwargs):
        self._adaptive_seed_log.clear()
        try:
            output, metadata = super()._smooth_leg_pass(*args, **kwargs)
        except BalanceRefinementError as exc:
            exc.diagnostics.update(
                balance_adaptive_seed_log=np.asarray(self._adaptive_seed_log, dtype=str).reshape(-1, 3),
                balance_rate_residual_names=np.array(["joint_velocity", "left_foot_velocity", "right_foot_velocity",
                                                     "joint_position", "ground_witness"]),
                balance_stance_anchor_mode="absolute_centre_XY_plus_ground_witness",
                balance_correction_rate_mode="soft_joint_root_penalties",
            )
            if self.adaptive_contact.contact_mode == "omni":
                count = len(exc.diagnostics["qpos"])
                exc.diagnostics.update(balance_hull_contacts=self._rate_source_contacts[:count],
                                       balance_hull_contact_mode="omni_source_schedule")
            raise
        if self.adaptive_contact.contact_mode == "omni":
            contacts = self._rate_source_contacts.copy()
            distances = np.full(len(output), np.nan)
            for frame in np.flatnonzero(contacts.any(axis=1)):
                points = metadata["balance_feet_after"][frame, contacts[frame, self._rate_sides]]
                try:
                    distances[frame] = outside_support(metadata["balance_com"][frame, :2], sole_polygon(points, 0.))
                except ValueError:
                    pass
            metadata.update(
                balance_hull_contacts=contacts,
                balance_hull_contact_mode="omni_source_schedule",
                balance_current_support_distances_ground_confirmed=metadata["balance_current_support_distances"],
                balance_current_support_distances=distances,
                balance_com_hull_ds_distances=np.where(contacts.all(axis=1), distances, np.nan),
            )
        metadata.update(
            balance_rate_residual_names=np.array(["joint_velocity", "left_foot_velocity", "right_foot_velocity",
                                                 "joint_position", "ground_witness"]),
            balance_adaptive_seed_log=np.asarray(self._adaptive_seed_log, dtype=str).reshape(-1, 3),
            balance_source_horizontal_speed=self._rate_contact_info["source_horizontal_speed"],
            balance_source_horizontal_speed_threshold=self.adaptive_contact.source_horizontal_speed,
            balance_actual_foot_velocity_margin=self.adaptive_contact.foot_velocity_margin,
            balance_stance_anchor_mode="absolute_centre_XY_plus_ground_witness",
            balance_correction_rate_mode="soft_joint_root_penalties",
            balance_frame_flow="original_Omni_SOCP_quintic_adaptive_current_frame_IK_FK",
        )
        return output, metadata
