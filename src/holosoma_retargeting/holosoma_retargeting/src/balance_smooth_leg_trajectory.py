"""Plan accepted foot goals as quintic XY paths before the final whole-leg source IK pass."""

import json
import logging
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src.balance import BalanceTarget, contact_mask, foot_side
from holosoma_retargeting.src.balance_com_hull_double_support import graded_leg_offsets
from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterRetargeter, center_metrics
from holosoma_retargeting.src.balance_leg_chain import identify_leg
from holosoma_retargeting.src.balance_source_offsets import source_anchor_error
from holosoma_retargeting.src.foot_placement_overlay import contact_phases
from holosoma_retargeting.src.support_hull_constraints import hull_length, hull_length_violation

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SmoothLegConfig:
    feasibility_restoration: bool = True
    """Reserve current-frame IK iterations for nearest-feasible pose repair."""
    avoid_leg_self_collision: bool = True
    """Use Omni's self-collision inequalities for left/right G1 leg body pairs."""
    minimum_support_length: float = 0.10
    """Minimum longest extent of the actual XY contact hull, metres. Flight is exempt."""
    lead_frames: int = 10
    minimum_shift: float = 0.002
    correction_velocity_weight: float = 0.5
    correction_acceleration_weight: float = 1.0
    tracking_tolerance: float = 0.01

    def __post_init__(self):
        if self.lead_frames < 2 or self.minimum_shift <= 0:
            raise ValueError("Smooth leg paths require >=2 lead frames and a positive minimum shift")
        values = [
            self.minimum_shift,
            self.correction_velocity_weight,
            self.correction_acceleration_weight,
            self.tracking_tolerance,
            self.minimum_support_length,
        ]
        if not np.isfinite(values).all() or min(values[1:3]) < 0 or values[-1] < 0 or self.tracking_tolerance <= 0:
            raise ValueError("Smooth leg weights must be finite and nonnegative")


def quintic_coefficients(p0, v0, a0, p1, v1, a1, duration):
    """Coefficients in normalized time s in [0,1], matching position/velocity/acceleration."""
    if duration <= 0:
        raise ValueError("Quintic duration must be positive")
    c0, c1, c2 = np.asarray(p0), np.asarray(v0) * duration, np.asarray(a0) * duration**2 / 2
    rhs = np.stack(
        [np.asarray(p1) - c0 - c1 - c2, np.asarray(v1) * duration - c1 - 2 * c2, np.asarray(a1) * duration**2 - 2 * c2]
    )
    high = np.linalg.solve(np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], dtype=float), rhs)
    return np.vstack([c0, c1, c2, high])


def evaluate_quintic(coefficients, times, duration):
    s = np.asarray(times) / duration
    return np.stack([s**i for i in range(6)], axis=-1) @ coefficients


def plan_leg_paths(nominal_feet, planned_feet, sides, contacts, changed, fallback, fps, cfg):
    """Convert phase goals into paths; nominal swing shape plus smooth XY correction."""
    count = len(nominal_feet)
    centers = np.stack([nominal_feet[:, sides == side, :2].mean(axis=1) for side in (0, 1)], axis=1)
    planned = np.stack([planned_feet[:, sides == side, :2].mean(axis=1) for side in (0, 1)], axis=1)
    velocity = np.gradient(centers, 1 / fps, axis=0) if count > 1 else np.zeros_like(centers)
    acceleration = np.gradient(velocity, 1 / fps, axis=0) if count > 1 else np.zeros_like(centers)
    planned_velocity = np.gradient(planned, 1 / fps, axis=0) if count > 1 else np.zeros_like(planned)
    planned_acceleration = np.gradient(planned_velocity, 1 / fps, axis=0) if count > 1 else np.zeros_like(planned)
    result, active = centers.copy(), np.zeros((count, 2), dtype=bool)
    records = []
    for side in (0, 1):
        previous_end, following_correction = None, False
        for foot, start, end in contact_phases(contacts):
            if foot != side:
                continue
            candidates = np.flatnonzero(changed[start : end + 1] & ~fallback[start : end + 1]) + start
            candidates = [
                k for k in candidates if np.linalg.norm(planned[k, side] - centers[k, side]) >= cfg.minimum_shift
            ]
            if start == 0 or not contacts[start - 1].any():
                if candidates:
                    records.append(dict(side=side, touchdown=start, reason="initial_or_flight_landing_kept_nominal"))
                previous_end, following_correction = end, False
                continue
            if not candidates and not following_correction:
                previous_end = end
                continue
            selected = candidates[-1] if candidates else start
            goal = planned[selected, side] if candidates else centers[start, side]
            begin = (
                previous_end
                if following_correction
                else max(0, start - cfg.lead_frames, previous_end if previous_end is not None else 0)
            )
            duration = (start - begin) / fps
            if duration <= 0:
                previous_end = end
                continue
            delta0 = (result[begin, side] if following_correction else planned[begin, side]) - centers[begin, side]
            # Contact departure/arrival have zero desired XY speed/acceleration.
            v0 = (
                -velocity[begin, side]
                if contacts[begin, side]
                else planned_velocity[begin, side] - velocity[begin, side]
            )
            a0 = (
                -acceleration[begin, side]
                if contacts[begin, side]
                else planned_acceleration[begin, side] - acceleration[begin, side]
            )
            coefficients = quintic_coefficients(
                delta0,
                v0,
                a0,
                goal - centers[start, side],
                -velocity[start, side],
                -acceleration[start, side],
                duration,
            )
            times = np.arange(start - begin + 1) / fps
            result[begin : start + 1, side] = centers[begin : start + 1, side] + evaluate_quintic(
                coefficients, times, duration
            )
            result[start : end + 1, side] = goal
            active[begin : end + 1, side] = True
            records.append(
                dict(
                    side=side,
                    begin=begin,
                    touchdown=start,
                    end=end,
                    goal=goal.tolist(),
                    source_goal_frame=int(selected),
                    coefficients=coefficients.tolist(),
                    duration=duration,
                )
            )
            previous_end, following_correction = end, True
        if following_correction and previous_end < count - 1:
            begin, end = previous_end, min(count - 1, previous_end + cfg.lead_frames)
            duration = (end - begin) / fps
            coefficients = quintic_coefficients(
                result[begin, side] - centers[begin, side],
                -velocity[begin, side],
                -acceleration[begin, side],
                np.zeros(2),
                np.zeros(2),
                np.zeros(2),
                duration,
            )
            result[begin : end + 1, side] = centers[begin : end + 1, side] + evaluate_quintic(
                coefficients, np.arange(end - begin + 1) / fps, duration
            )
            active[begin : end + 1, side] = True
    return result, active, records


@dataclass
class LegCorrectionTarget:
    indices: np.ndarray
    nominal: np.ndarray
    previous: np.ndarray
    previous_previous: np.ndarray
    velocity_weight: float
    acceleration_weight: float

    def costs(self, current):
        correction = current[self.indices] - self.nominal
        return [
            self.velocity_weight * cp.sum_squares(correction - self.previous),
            self.acceleration_weight * cp.sum_squares(correction - 2 * self.previous + self.previous_previous),
        ]


class SmoothLegRetargeter(ForwardCenterRetargeter):
    def __init__(self, *args, smooth_leg=None, **kwargs):
        self.smooth_leg = smooth_leg or SmoothLegConfig()
        self._ik_feasibility_restoration = self.smooth_leg.feasibility_restoration
        self._support_hull_minimum_length = self.smooth_leg.minimum_support_length
        super().__init__(*args, **kwargs)

    def retarget_motion(self, *args, initial_motion=None, initial_cost=np.nan, **kwargs):
        if initial_motion is None:
            raise ValueError(
                "Balance stage requires saved nominal Omni motion; use robot_retarget_smooth_legs.py "
                "to run the isolated original stage first, or supply --resume-retargeted"
            )
        return super().retarget_motion(*args, initial_motion=initial_motion, initial_cost=initial_cost, **kwargs)

    def _smooth_leg_pass(self, motion, metadata, contexts, sequences, locked, nominal, original):
        contacts = contact_mask(sequences)
        baseline = metadata["qpos_before_balance"].copy()
        _, nominal_feet = self._balance_kinematics.trajectory(baseline)
        _, planned_feet = self._balance_kinematics.trajectory(motion)
        sides = np.array([foot_side(name) for name in self.foot_links])
        changed = metadata.get("balance_com_hull_changed_frames", np.zeros(len(motion), dtype=bool)) | metadata.get(
            "balance_com_hull_ds_changed_frames", np.zeros(len(motion), dtype=bool)
        )
        paths, active, records = plan_leg_paths(
            nominal_feet,
            planned_feet,
            sides,
            contacts,
            changed,
            metadata.get("balance_com_hull_ds_fallback_frames", np.zeros(len(motion), dtype=bool)),
            self.balance.fps,
            self.smooth_leg,
        )
        if not active.any():
            com, feet = self._balance_kinematics.trajectory(motion)
            metadata.update(
                balance_com=com,
                balance_feet_after=feet,
                balance_smooth_leg_paths_xy=paths,
                balance_smooth_leg_active=active,
                balance_smooth_leg_path_records=np.array([json.dumps(record) for record in records], dtype=str),
                balance_smooth_leg_failures=np.array([], dtype=str),
                balance_smooth_leg_validation="no_supported_trajectory_edits_keep_existing_motion",
            )
            return motion.copy(), metadata
        output, failures = motion.copy(), []
        anchors = {}
        errors = np.full((len(motion), 2), np.nan)
        leg_indices = []
        for side in (0, 1):
            chain = identify_leg(
                self.robot_model, np.asarray(self._balance_kinematics.foot_ids)[sides == side], baseline[0]
            )
            leg_indices.extend(chain.qpos_indices.tolist())
        local = np.array(
            [int(np.flatnonzero(self.q_a_indices == index)[0]) for index in sorted(set(leg_indices))], dtype=int
        )
        for frame in range(len(motion)):
            for side in (0, 1):
                if not contacts[frame, side]:
                    anchors.pop(side, None)
            if frame == 0 or not active[frame].any() or not contacts[frame].any():
                _, actual = self._balance_kinematics.forward(output[frame])
                anchors = {side: actual[sides == side].copy() for side in (0, 1) if contacts[frame, side]}
                continue
            goals = nominal_feet[frame].copy()
            hard = contacts[frame].copy()
            soft = ~contacts[frame] & active[frame]
            landing = np.zeros(2, dtype=bool)
            for side in (0, 1):
                mask = sides == side
                if active[frame, side]:
                    goals[mask, :2] += paths[frame, side] - goals[mask, :2].mean(axis=0)
                if contacts[frame, side] and side in anchors:
                    goals[mask] += anchors[side].mean(axis=0) - goals[mask].mean(axis=0)
                    goals[mask, 2] = anchors[side][:, 2]
                elif contacts[frame, side]:
                    hard[side] = False
                    soft[side] = landing[side] = True
            offsets = graded_leg_offsets(
                list(self.laplacian_match_links),
                sides,
                goals,
                nominal_feet[frame],
                int(np.flatnonzero(soft)[0]) if soft.any() else -1,
                self.double_support.thigh_weight,
            )
            lap, adjacency, points = contexts[frame].target_point_offsets(offsets)
            target = BalanceTarget(
                None,
                goals,
                hard,
                track_swing=False,
                soft_xy_sides=soft,
                landing_z_sides=landing,
                relative_stance=True,
                fixed_stance_center=True,
            )
            previous = output[max(0, frame - 1)]
            delta1 = previous[self.q_a_indices[local]] - baseline[max(0, frame - 1), self.q_a_indices[local]]
            delta2 = (
                output[max(0, frame - 2), self.q_a_indices[local]]
                - baseline[max(0, frame - 2), self.q_a_indices[local]]
            )
            temporal = LegCorrectionTarget(
                local,
                baseline[frame, self.q_a_indices[local]],
                delta1,
                delta2,
                self.smooth_leg.correction_velocity_weight,
                self.smooth_leg.correction_acceleration_weight,
            )
            used_fallback = False
            try:
                pose, _ = self.iterate(
                    q_locked=locked[frame],
                    q_n=previous.copy(),
                    q_t_last=previous,
                    target_laplacian=lap,
                    adj_list=adjacency,
                    obj_pts_local=points,
                    foot_sticking={"L_Toe": bool(contacts[frame, 0]), "R_Toe": bool(contacts[frame, 1])},
                    q_a_nominal=None if nominal is None else nominal[frame, self.q_a_indices],
                    w_nominal_tracking=self.w_nominal_tracking_init
                    if original
                    else self.w_nominal_tracking_init * np.exp(-frame / self.nominal_tracking_tau),
                    n_iter=self.balance.ik_iterations,
                    frame_idx=frame,
                    balance_target=target,
                    retain_best_feasible=True,
                    leg_motion_target=temporal if len(local) else None,
                )
                _, actual = self._balance_kinematics.forward(pose)
                if (
                    not np.isfinite(pose).all()
                    or not np.isfinite(actual).all()
                    or source_anchor_error(actual, sides, target) > self.balance.contact_tolerance * 1.1
                ):
                    raise RuntimeError("Smooth leg FK failed anchor validation")
                output[frame] = pose
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                used_fallback = True
                output[frame] = baseline[frame]
                _, actual = self._balance_kinematics.forward(output[frame])
                failures.append(dict(frame=frame, reason=str(exc), fallback="original_omni"))
                LOGGER.warning("SMOOTH-LEG frame=%d failed: %s; using original Omni", frame, exc)
            for side in (0, 1):
                if contacts[frame, side] and (side not in anchors or used_fallback):
                    anchors[side] = actual[sides == side].copy()
                if active[frame, side]:
                    errors[frame, side] = np.linalg.norm(actual[sides == side, :2].mean(axis=0) - paths[frame, side])
        com, feet = self._balance_kinematics.trajectory(output)
        distances = np.full(len(motion), np.nan)
        centers = np.full(len(motion), np.nan)
        for frame in np.flatnonzero(contacts.all(axis=1)):
            metrics = center_metrics(com[frame], feet[frame], self.forward_center)
            distances[frame], centers[frame] = metrics["distance"], metrics["center_error"]
        tracking = errors[np.isfinite(errors)]
        tracking_ok = bool(not failures and np.all(tracking <= self.smooth_leg.tracking_tolerance))
        touchdown_distances = np.array(
            [
                center_metrics(
                    com[json.loads(event)["touchdown"]], feet[json.loads(event)["touchdown"]], self.forward_center
                )["distance"]
                for event in metadata.get("balance_com_hull_events", [])
            ]
        )
        metadata.update(
            balance_com=com,
            balance_feet_after=feet,
            balance_frame_flow="forward_foot_plans_then_quintic_trajectories_then_source_leg_ik",
            balance_smooth_leg_paths_xy=paths,
            balance_smooth_leg_active=active,
            balance_smooth_leg_path_records=np.array([json.dumps(record) for record in records], dtype=str),
            balance_smooth_leg_errors_xy=errors,
            balance_com_hull_ds_distances=distances,
            balance_com_hull_ds_center_errors=centers,
            balance_smooth_leg_tracking_ok=tracking_ok,
            balance_smooth_leg_touchdown_distances=touchdown_distances,
            balance_com_hull_touchdown_distances_after_ds=touchdown_distances,
            balance_smooth_leg_failures=np.array([json.dumps(failure) for failure in failures], dtype=str),
            balance_converged=tracking_ok
            and bool(np.all(distances[np.isfinite(distances)] <= self.com_hull.containment_tolerance))
            and bool(np.all(touchdown_distances <= self.com_hull.containment_tolerance)),
            balance_smooth_leg_validation="geometric_tracking_only_not_dynamic_balance",
        )
        return output, metadata

    def _refine_balance(self, motion, contexts, sequences, locked, nominal, original, **kwargs):
        planned, metadata = super()._refine_balance(motion, contexts, sequences, locked, nominal, original, **kwargs)
        output, metadata = self._smooth_leg_pass(planned, metadata, contexts, sequences, locked, nominal, original)
        contacts = np.asarray(metadata.get("balance_contacts", contact_mask(sequences)), dtype=bool)
        sides = np.array([foot_side(name) for name in self.foot_links])
        lengths = np.full(len(output), np.nan)
        violations = np.zeros(len(output))
        for frame in np.flatnonzero(contacts.any(axis=1)):
            selected = contacts[frame, sides]
            points = metadata["balance_feet_after"][frame, selected, :2]
            lengths[frame] = hull_length(points)[0]
            violations[frame] = hull_length_violation(points, self._support_hull_minimum_length)
        metadata.update(
            balance_pipeline_stages="original_omni_checkpoint_then_balance_and_smoothing",
            balance_nominal_stage_isolated=True,
            balance_ik_feasibility_restoration=self._ik_feasibility_restoration,
            balance_omni_self_collision_enabled=self._self_collision_enabled,
            balance_omni_self_collision_pairs=np.array(self._self_collision_config.pairs, dtype=str)
            if self._self_collision_config is not None else np.empty((0, 2), dtype=str),
            balance_omni_self_collision_tolerance=self._self_collision_tolerance,
            balance_support_hull_minimum_length=self._support_hull_minimum_length,
            balance_support_hull_lengths=lengths,
            balance_support_hull_violations=violations,
            balance_support_hull_ok=bool(np.all(violations <= 1e-6)),
        )
        metadata["balance_converged"] = bool(metadata.get("balance_converged", False) and np.all(violations <= 1e-6))
        return output, metadata
