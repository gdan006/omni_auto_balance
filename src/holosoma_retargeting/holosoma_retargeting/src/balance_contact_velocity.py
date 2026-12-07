"""Separate contact-height and frame-rate constrained balance variant."""

import json
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from holosoma_retargeting.src.balance import BalanceRefinementError, contact_mask, foot_side
from holosoma_retargeting.src.balance_contact_transition import confirmed_contacts, refine_contact_transitions
from holosoma_retargeting.src.balance_persistent_anchors import PersistentAnchorRetargeter

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContactVelocityConfig:
    ground_tolerance: float = .03
    touch_tolerance: float = .003
    """Actual sphere surface must be within 3 mm of ground to enter current support."""
    source_height: float = .05
    vertical_speed: float = .4
    min_contact_frames: int = 2
    joint_correction_speed: float = 4.0
    """Shared correction-rate cap for all scalar joints and motions, rad/s for hinges."""
    base_correction_speed: float = .75
    """Shared root translation correction-rate cap, m/s; absolute joint URDF limits remain hard."""
    angular_correction_speed: float = 2.0
    foot_correction_speed: float = .75

    def __post_init__(self):
        values = [value for key, value in vars(self).items() if key != "min_contact_frames"]
        if not np.isfinite(values).all() or min(values) <= 0 or self.min_contact_frames < 1:
            raise ValueError("Contact/rate thresholds must be finite and positive")


def height_gated_contacts(source_contacts, human_toes, feet, sides, fps, ground, cfg):
    """Conservative kinematic estimate; no stationary airborne foot is support."""
    if not np.isfinite(human_toes).all() or not np.isfinite(feet).all():
        raise ValueError("Nonfinite source/robot feet in contact estimation")
    floor = float(np.quantile(human_toes[:, :, 2], .01))
    dz = np.zeros(source_contacts.shape)
    if len(dz) > 1:
        dz[1:] = np.abs(np.diff(human_toes[:, :, 2], axis=0)) * fps
        dz[0] = dz[1]
    height = np.stack([feet[:, sides == side, 2].min(axis=1) for side in (0, 1)], axis=1)
    result = (source_contacts & (height <= ground + cfg.ground_tolerance)
              & (human_toes[:, :, 2] <= floor + cfg.source_height) & (dz <= cfg.vertical_speed))
    for side in (0, 1):
        edges = np.diff(np.r_[False, result[:, side], False].astype(int))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            if end - start < cfg.min_contact_frames:
                result[start:end, side] = False
    return result, dict(source_floor=floor, nominal_sole_min_z=height, source_vertical_speed=dz)


def urdf_velocity_limits(path, model):
    """Read scalar-joint velocity limits by name, never by assumed array order."""
    limits = {}
    for joint in ET.parse(path).getroot().findall("joint"):
        limit = joint.find("limit")
        if limit is not None and "velocity" in limit.attrib:
            limits[joint.attrib["name"]] = float(limit.attrib["velocity"])
    indices, values = [], []
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        name = model.joint(joint).name
        if name not in limits or not np.isfinite(limits[name]) or limits[name] <= 0:
            raise ValueError(f"Missing/invalid URDF velocity limit for {name}")
        indices.append(int(model.jnt_qposadr[joint]))
        values.append(limits[name])
    return np.asarray(indices, dtype=int), np.asarray(values)


def correction_rotation_reference(previous, nominal_previous, nominal_current):
    def rotation(q):
        return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])
    value = (rotation(previous) * rotation(nominal_previous).inv() * rotation(nominal_current)).as_quat()
    return value[[3, 0, 1, 2]]


def quaternion_cone(candidate, reference, max_angle):
    """Scale-invariant SOCP angle bound, valid after quaternion normalization."""
    if not 0 < max_angle < np.pi:
        raise ValueError("Per-frame angular correction must be in (0, pi)")
    scalar = reference @ candidate
    perpendicular = candidate - scalar * reference
    return [scalar >= 0, cp.norm(perpendicular) <= np.tan(max_angle / 2) * scalar]


@dataclass
class RateLegTarget:
    temporal: object
    retargeter: object
    frame: int

    def costs(self, current):
        return self.temporal.costs(current)

    def constraints(self, q, dqa):
        return self.retargeter._rate_constraints(self.frame, q, dqa)


class ContactVelocityRetargeter(PersistentAnchorRetargeter):
    """Unchanged nominal Omni; height-corrected contacts and bounded final updates."""

    def __init__(self, *args, contact_velocity=None, **kwargs):
        self.contact_velocity = contact_velocity or ContactVelocityConfig()
        self._rate_active = False
        super().__init__(*args, **kwargs)
        self._rate_joint_indices, self._rate_joint_limits = urdf_velocity_limits(
            Path(self.robot_model_path), self.robot_model
        )
        self._rate_sides = np.array([foot_side(name) for name in self.foot_links])
        if not np.array_equal(self.q_a_indices, np.arange(self.nq)):
            raise ValueError("Contact/rate variant requires all robot qpos coordinates to be optimized")
        if self.contact_velocity.angular_correction_speed / self.balance.fps >= np.pi:
            raise ValueError("Angular correction per frame must be less than pi")

    def retarget_motion(self, *args, initial_motion=None, initial_cost=np.nan, **kwargs):
        if initial_motion is None:
            raise ValueError("Run the isolated original Omni stage first, or supply its checkpoint")
        human = kwargs.get("human_joint_motions", args[0] if args else None)
        sequences = kwargs.get("foot_sticking_sequences", args[5] if len(args) > 5 else None)
        if human is None or sequences is None:
            raise ValueError("Human source and original contact schedule are required")
        self._rate_baseline = initial_motion.copy()
        _, self._rate_nominal_feet = self._balance_kinematics.trajectory(initial_motion)
        toe_names = self.task_constants.TOE_NAMES if hasattr(self.task_constants, "TOE_NAMES") else None
        if toe_names is None:
            # Task mappings contain the two source landmarks mapped to foot/toe bodies.
            toe_names = []
            for side in (0, 1):
                candidates = [name for name, body in self.laplacian_match_links.items()
                              if body.lower().startswith("left" if side == 0 else "right")
                              and any(part in body.lower() for part in ("ankle", "foot"))]
                toe_names.append(candidates[-1] if candidates else None)
        if any(name not in self.demo_joints for name in toe_names):
            raise ValueError("Could not identify source toe landmarks")
        toes = human[:, [self.demo_joints.index(name) for name in toe_names]]
        self._rate_source_contacts = contact_mask(sequences)
        self._rate_contacts, self._rate_contact_info = self._estimate_contacts(
            self._rate_source_contacts, toes, self._rate_nominal_feet, self._rate_sides,
            self.balance.fps, self.balance.ground_height, self.contact_velocity,
        )
        corrected = [{"L_Toe": bool(a), "R_Toe": bool(b)} for a, b in self._rate_contacts]
        LOGGER.info("CONTACT-RATE: removed %d unsupported source contact flags; nominal Omni is unchanged",
                    int((self._rate_source_contacts & ~self._rate_contacts).sum()))
        if len(args) > 5:
            args = list(args)
            args[5] = corrected
        else:
            kwargs["foot_sticking_sequences"] = corrected
        return super().retarget_motion(*args, initial_motion=initial_motion, initial_cost=initial_cost, **kwargs)

    def _estimate_contacts(self, *args):
        return height_gated_contacts(*args)

    def _leg_target_factory(self, frame, temporal):
        return RateLegTarget(temporal, self, frame)

    def iterate(self, *args, **kwargs):
        if not self._rate_active:
            return super().iterate(*args, **kwargs)
        self._rate_previous = kwargs["q_t_last"] if "q_t_last" in kwargs else args[2]
        frame = kwargs.get("frame_idx", 0)
        # Carry the previous correction onto THIS frame's Omni pose. Starting
        # all iterations at q[t-1] can put the entire correction-rate box
        # outside the first 0.2 trust region during a fast original movement.
        # This is only a seed; FK/rate/physical acceptance still gates output.
        seed = self._rate_reference(self._rate_previous, frame)
        if len(args) > 1:
            args = list(args)
            args[1] = seed
        else:
            kwargs["q_n"] = seed
        return super().iterate(*args, **kwargs)

    def _rate_reference(self, previous, frame):
        nominal = self._rate_baseline[frame]
        old_nominal = self._rate_baseline[max(0, frame - 1)]
        reference = nominal + previous - old_nominal
        reference[3:7] = correction_rotation_reference(previous[3:7], old_nominal[3:7], nominal[3:7])
        return reference

    def _rate_constraints(self, frame, q, dqa):
        previous, cfg, dt = self._rate_previous, self.contact_velocity, 1 / self.balance.fps
        reference = self._rate_reference(previous, frame)
        current = q + dqa  # This variant validates q_a_indices == arange(nq).
        joint = self._rate_joint_indices
        constraints = [
            cp.abs(current[joint] - previous[joint]) <= self._rate_joint_limits * dt,
            cp.abs(current[joint] - reference[joint]) <= cfg.joint_correction_speed * dt,
            cp.norm(current[:3] - reference[:3]) <= cfg.base_correction_speed * dt,
        ]
        # Select the same quaternion hemisphere as the current iterate. q and -q
        # describe the same physical orientation; crossing the origin is excluded.
        quat_reference = reference[3:7].copy()
        if q[3:7] @ quat_reference < 0:
            quat_reference *= -1
        constraints.extend(quaternion_cone(current[3:7], quat_reference, cfg.angular_correction_speed * dt))
        jacobians, positions, _ = self._calc_manipulator_jacobians(q, links=self.foot_links, obj_frame=False)
        _, previous_feet = self._balance_kinematics.forward(previous)
        for side in (0, 1):
            mask = self._rate_sides == side
            names = [name for name in self.foot_links if foot_side(name) == side]
            point = np.mean([positions[name] for name in names], axis=0)
            jac = np.mean([jacobians[name][:, self.q_a_indices] for name in names], axis=0)
            goal = (self._rate_nominal_feet[frame, mask].mean(axis=0) + previous_feet[mask].mean(axis=0)
                    - self._rate_nominal_feet[max(0, frame - 1), mask].mean(axis=0))
            constraints.append(cp.norm(point + jac @ dqa - goal) <= cfg.foot_correction_speed * dt)
        # A planted foot keeps one already-confirmed sphere surface on ground.
        # Pending landings are soft approaches, so this never forces a drop at
        # a source-only touchdown flag. Full FK verifies the same witness rule.
        foot_names = list(self.foot_links)
        for marker in getattr(self, "_execution_ground_markers", []):
            name = foot_names[marker]
            predicted = positions[name][2] + jacobians[name][2] @ dqa
            plane = self.balance.ground_height + self._balance_kinematics.marker_heights[marker]
            constraints += [predicted >= plane - self.penetration_tolerance,
                            predicted <= plane + cfg.touch_tolerance * .9]
        return constraints

    def _rate_errors(self, pose, previous, frame):
        cfg, dt = self.contact_velocity, 1 / self.balance.fps
        reference = self._rate_reference(previous, frame)
        joint = self._rate_joint_indices
        _, feet = self._balance_kinematics.forward(pose)
        _, previous_feet = self._balance_kinematics.forward(previous)
        angle = 2 * np.arccos(np.clip(abs(pose[3:7] @ reference[3:7]), 0., 1.))
        foot_error = 0.
        for side in (0, 1):
            mask = self._rate_sides == side
            expected = (self._rate_nominal_feet[frame, mask].mean(axis=0) + previous_feet[mask].mean(axis=0)
                        - self._rate_nominal_feet[max(0, frame - 1), mask].mean(axis=0))
            foot_error = max(foot_error, float(np.linalg.norm(feet[mask].mean(axis=0) - expected)))
        return dict(
            joint_velocity=float(np.max(np.abs(pose[joint] - previous[joint]) - self._rate_joint_limits * dt)),
            joint_correction=float(np.max(np.abs(pose[joint] - reference[joint]) - cfg.joint_correction_speed * dt)),
            base_correction=float(np.linalg.norm(pose[:3] - reference[:3]) - cfg.base_correction_speed * dt),
            angular_correction=float(angle - cfg.angular_correction_speed * dt),
            foot_correction=float(foot_error - cfg.foot_correction_speed * dt),
        )

    def _additional_pose_violation(self, pose, previous, frame):
        if not self._rate_active or frame == 0:
            return 0.
        errors = self._rate_errors(pose, previous, frame)
        if not np.isfinite(list(errors.values())).all():
            return np.inf
        hard = getattr(self, "_execution_hard", np.zeros(2, dtype=bool))
        if hard.any():
            _, feet = self._balance_kinematics.forward(pose)
            confirmed = self._current_support_contacts(feet, hard)
            if np.any(hard & ~confirmed):
                return np.inf
        return max(0., max(errors.values()) - 1e-6) / 1e-6

    def _current_support_contacts(self, feet, requested):
        return confirmed_contacts(feet, requested, self._rate_sides, self.balance.ground_height,
                                  self._balance_kinematics.marker_heights, self.contact_velocity.touch_tolerance,
                                  self.penetration_tolerance)[0]

    def _align_landing_goals(self, goals, landing):
        result = goals.copy()
        for side in np.flatnonzero(landing):
            mask = self._rate_sides == side
            clearance = result[mask, 2] - self._balance_kinematics.marker_heights[mask] - self.balance.ground_height
            result[mask, 2] -= float(clearance.min())
        return result

    def _smooth_leg_pass(self, *args, **kwargs):
        self._rate_active = True
        try:
            output, metadata = refine_contact_transitions(self, *args, **kwargs)
        except BalanceRefinementError as exc:
            saved = exc.diagnostics
            frame = int(saved["failure_frame"])
            if frame > 0 and np.isfinite(saved["failed_ik_pose"]).all():
                saved["failed_rate_residuals"] = json.dumps(
                    self._rate_errors(saved["failed_ik_pose"], saved["qpos"][-1], frame)
                )
            saved["balance_contacts_source"] = self._rate_source_contacts[:frame]
            saved["balance_contacts_planning"] = self._rate_contacts[:frame]
            saved["balance_rate_joint_indices"] = self._rate_joint_indices
            saved["balance_rate_joint_velocity_limits"] = self._rate_joint_limits
            saved["balance_marker_heights"] = self._balance_kinematics.marker_heights
            saved["balance_contact_admission"] = "one_ground_point_per_foot"
            saved["balance_contact_ground_tolerance"] = self.contact_velocity.touch_tolerance
            saved["balance_contact_penetration_tolerance"] = self.penetration_tolerance
            saved["balance_support_marker_mask"] = saved["balance_contacts"][:, self._rate_sides]
            raise
        finally:
            self._rate_active = False
        rate_errors = np.array([list(self._rate_errors(output[k], output[k-1], k).values())
                                for k in range(1, len(output))]).reshape(-1, 5)
        if rate_errors.size and np.max(rate_errors) > 1e-6:
            raise RuntimeError("Internal error: output bypassed current-frame rate validation")
        feet = metadata["balance_feet_after"]
        actual_contacts, witnesses = confirmed_contacts(
            feet, self._rate_contacts, self._rate_sides, self.balance.ground_height,
            self._balance_kinematics.marker_heights, self.contact_velocity.touch_tolerance, self.penetration_tolerance,
        )
        marker_mask = actual_contacts[:, self._rate_sides]
        metadata.update(
            balance_contacts_source=self._rate_source_contacts, balance_contacts_planning=self._rate_contacts,
            balance_contacts=actual_contacts, balance_support_marker_mask=marker_mask,
            balance_ground_contact_marker_mask=witnesses,
            balance_marker_heights=self._balance_kinematics.marker_heights,
            balance_contact_admission="one_ground_point_per_foot",
            balance_contact_source="FK-confirmed actual sphere surface; scheduled contact is only a request",
            balance_contact_ground_tolerance=self.contact_velocity.touch_tolerance,
            balance_contact_penetration_tolerance=self.penetration_tolerance,
            balance_contact_source_floor=self._rate_contact_info["source_floor"],
            balance_contact_nominal_sole_min_z=self._rate_contact_info["nominal_sole_min_z"],
            balance_rate_limits=np.array(list(vars(self.contact_velocity).values())),
            balance_rate_limit_names=np.array(list(vars(self.contact_velocity))),
            balance_rate_residuals=rate_errors,
            balance_rate_residual_names=np.array(["joint_velocity", "joint_correction", "base_correction",
                                                 "angular_correction", "foot_correction"]),
            balance_rate_ok=True, balance_rate_joint_indices=self._rate_joint_indices,
            balance_rate_joint_velocity_limits=self._rate_joint_limits,
            balance_frame_flow="original_omni_SOCP_continuous_XYZ_handoff_FK_ground_confirmation",
            balance_contact_transition_version=2,
        )
        return output, metadata
