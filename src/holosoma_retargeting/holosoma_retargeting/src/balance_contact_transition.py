"""FK-confirmed support and continuous correction transfer through liftoff."""

import json
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src import balance_persistent_anchors as anchors_module
from holosoma_retargeting.src.balance import (
    BalanceRefinementError,
    BalanceTarget,
    contact_mask,
    outside_support,
    sole_polygon,
)
from holosoma_retargeting.src.balance_com_hull_double_support import graded_leg_offsets
from holosoma_retargeting.src.balance_leg_chain import identify_leg
from holosoma_retargeting.src.balance_persistent_anchors import anchored_pose_errors, anchored_pose_violation
from holosoma_retargeting.src.balance_smooth_leg_trajectory import (
    LegCorrectionTarget,
    evaluate_quintic,
    quintic_coefficients,
)
from holosoma_retargeting.src.touchdown_anchor import TouchdownAnchors, TOUCHDOWN_XY_FK_PRECISION


def confirmed_contacts(feet, requested, sides, ground, radii, tolerance, penetration=.001):
    """Each included FOOT needs >=1 real ground witness; a future footprint is not support."""
    clearance = np.asarray(feet)[..., 2] - ground - np.asarray(radii)
    witness = np.isfinite(clearance) & (clearance >= -penetration) & (clearance <= tolerance)
    confirmed = np.asarray(requested, dtype=bool) & np.stack(
        [witness[..., sides == side].any(axis=-1) for side in (0, 1)], axis=-1
    )
    return confirmed, witness


@dataclass
class CorrectionRelease:
    start: int
    frames: int
    coefficients: np.ndarray
    fps: float

    @classmethod
    def create(cls, frame, correction, velocity, fps, lead_frames, speed):
        velocity = np.asarray(velocity).copy()
        velocity *= min(1., speed / max(float(np.linalg.norm(velocity)), 1e-12))
        count = max(lead_frames, int(np.ceil(1.875 * np.linalg.norm(correction) * fps / speed)), 2)
        for _ in range(24):
            duration = count / fps
            coeff = quintic_coefficients(correction, velocity, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), duration)
            times = np.linspace(0, duration, 101)
            derivative = np.stack([i * (times / duration) ** (i - 1) / duration for i in range(1, 6)], axis=-1) @ coeff[1:]
            if np.max(np.linalg.norm(derivative, axis=1)) <= speed * (1 + 1e-8):
                return cls(frame - 1, count, coeff, fps)
            count = int(np.ceil(count * 1.4))
        raise ValueError("Could not construct a rate-bounded correction release")

    def value(self, frame):
        t = np.clip(frame - self.start, 0, self.frames) / self.fps
        return evaluate_quintic(self.coefficients, np.array([t]), self.frames / self.fps)[0]


def graded_xyz_offsets(names, sides, goals, nominal, moving, thigh_weight):
    result = graded_leg_offsets(names, sides, goals, nominal, moving, thigh_weight)
    dz = np.array([(goals[sides == side, 2] - nominal[sides == side, 2]).mean() for side in (0, 1)])
    for i, name in enumerate(names):
        name = name.lower()
        side = 0 if name.startswith(("left", "l_")) else 1 if name.startswith(("right", "r_")) else -1
        if side < 0:
            continue
        weight = (1. if "toe" in name or "foot" in name else (.8 if side == moving else 1.) if "ankle" in name
                  else .35 if "knee" in name or name in ("leftleg", "rightleg")
                  else thigh_weight if any(x in name for x in ("hip", "thigh", "upleg")) else 0.)
        result[i, 2] = weight * dz[side]
    return result


def refine_contact_transitions(r, motion, metadata, contexts, sequences, locked, nominal, original):
    """Final current-frame IK only. Planned contacts never latch an airborne foot."""
    requested = contact_mask(sequences)
    baseline = metadata["qpos_before_balance"].copy()
    _, nominal_feet = r._balance_kinematics.trajectory(baseline)
    _, planned_feet = r._balance_kinematics.trajectory(motion)
    sides, radii = r._rate_sides, r._balance_kinematics.marker_heights
    count, fps, cfg = len(motion), r.balance.fps, r.contact_velocity
    centres = np.stack([nominal_feet[:, sides == side].mean(axis=1) for side in (0, 1)], axis=1)
    changed = metadata.get("balance_com_hull_changed_frames", np.zeros(count, dtype=bool)) | metadata.get(
        "balance_com_hull_ds_changed_frames", np.zeros(count, dtype=bool)
    )
    paths, active, records = anchors_module.plan_leg_paths(
        nominal_feet, planned_feet, sides, requested, changed,
        metadata.get("balance_com_hull_ds_fallback_frames", np.zeros(count, dtype=bool)), fps, r.smooth_leg,
    )
    output = baseline.copy()
    initial_pose = getattr(r, '_contact_initial_pose', None)
    if initial_pose is not None:
        if initial_pose.shape != baseline[0].shape or not np.isfinite(initial_pose).all():
            raise ValueError('Invalid contact initialization pose')
        output[0] = initial_pose.copy()
    actual_contacts = np.zeros_like(requested)
    phase_anchors, phase_starts, releases = {}, {}, {}
    fixed_touchdown = bool(getattr(r, "_fixed_touchdown_xy", False))
    latch = TouchdownAnchors() if fixed_touchdown else None
    anchor_positions = np.full((count, 2, 3), np.nan)
    anchor_errors = np.full_like(anchor_positions, np.nan)
    starts = np.full((count, 2), -1, dtype=int)
    hard_log = np.zeros_like(requested)
    exact_log = np.zeros_like(requested)
    latched_log = np.zeros_like(requested)
    soft_log = np.zeros_like(requested)
    modes = np.full(count, "", dtype="U48")
    goals_log, actual_log = nominal_feet.copy(), nominal_feet.copy()
    handoff = np.zeros_like(requested)
    correction_log = np.zeros((count, 2, 3))
    checks_log, failures = ["[]"] * count, []
    local = None

    def ground_contacts(feet, schedule):
        return confirmed_contacts(feet, schedule, sides, r.balance.ground_height, radii,
                                  cfg.touch_tolerance, r.penetration_tolerance)[0]

    for frame in range(count):
        previous = output[max(0, frame - 1)].copy()
        _, previous_feet = r._balance_kinematics.forward(previous)
        old_centres = np.stack([previous_feet[sides == side].mean(axis=0) for side in (0, 1)])
        old_correction = old_centres - centres[max(0, frame - 1)]
        if latch is not None:
            latch.release_lifted(requested[frame])
        for side in (0, 1):
            if not requested[frame, side]:
                phase_anchors.pop(side, None)
                phase_starts.pop(side, None)
        hard = np.array([requested[frame, side] and side in phase_anchors for side in (0, 1)])
        exact = np.array([hard[side] and latch is not None and side in latch.points for side in (0, 1)])
        exact_log[frame] = exact
        r._execution_hard = hard.copy()
        goals = nominal_feet[frame].copy()
        soft = np.zeros(2, dtype=bool)
        for side in (0, 1):
            mask = sides == side
            if hard[side]:
                goals[mask] += phase_anchors[side].mean(axis=0) - goals[mask].mean(axis=0)
                if getattr(r, "_execution_stance_xy_only", False):
                    goals[mask, 2] = nominal_feet[frame, mask, 2]
                else:
                    goals[mask, 2] = phase_anchors[side][:, 2]
                releases.pop(side, None)
                continue
            desired = np.zeros(3)
            if active[frame, side]:
                desired[:2] = paths[frame, side] - centres[frame, side, :2]
                releases.pop(side, None)
            elif requested[frame, side]:
                # A scheduled landing which has not actually reached ground:
                # retain the achieved XY placement while descending smoothly.
                desired[:2] = old_correction[side, :2]
                releases.pop(side, None)
            else:
                if side not in releases and frame and np.linalg.norm(old_correction[side]) > 1e-5:
                    velocity = (old_correction[side] - correction_log[max(0, frame - 2), side]) * fps
                    releases[side] = CorrectionRelease.create(frame, old_correction[side], velocity, fps,
                                                              r.smooth_leg.lead_frames, cfg.foot_correction_speed)
                if side in releases:
                    curve = releases[side]
                    desired = curve.value(frame)
                    handoff[frame, side] = frame <= curve.start + curve.frames
                    if not handoff[frame, side]:
                        releases.pop(side)
            if requested[frame, side]:
                # Preserve the nominal foot tilt; move the lowest sphere surface
                # to the plane as a SOFT XYZ goal, never as a touchdown Z jump.
                desired[2] = -float(np.min(nominal_feet[frame, mask, 2] - radii[mask] - r.balance.ground_height))
            elif active[frame, side]:
                future = np.flatnonzero(requested[frame + 1:, side])
                remaining = int(future[0]) + 1 if len(future) else r.smooth_leg.lead_frames + 1
                desired[2] = old_correction[side, 2] * remaining / (remaining + 1)
            # Also bound requests at active/inactive and new-plan boundaries.
            delta = desired - old_correction[side]
            desired = old_correction[side] + delta * min(1., cfg.foot_correction_speed / fps / max(np.linalg.norm(delta), 1e-12))
            goals[mask] += desired
            soft[side] = (active[frame, side] or requested[frame, side] or handoff[frame, side]
                          or np.linalg.norm(desired) > 1e-5)
        target = BalanceTarget(None, goals, hard, track_swing=False, soft_xy_sides=soft,
                               relative_stance=True, fixed_stance_center=True, soft_z_sides=soft,
                               stance_center_xy_only=getattr(r, "_execution_stance_xy_only", False),
                               exact_stance_center_xy=bool(exact.any()),
                               exact_stance_center_sides=exact)
        r._execution_ground_markers = [
            int(np.flatnonzero(sides == side)[np.argmin(np.abs(
                phase_anchors[side][:, 2] - radii[sides == side] - r.balance.ground_height
            ))]) for side in np.flatnonzero(hard)
        ]
        goals_log[frame], hard_log[frame], soft_log[frame] = goals, hard, soft

        def violation(pose):
            if not np.isfinite(pose).all():
                return np.inf
            _, feet = r._balance_kinematics.forward(pose)
            score = anchored_pose_violation(feet, previous_feet, sides, target,
                                            r.balance.contact_tolerance, r.foot_sticking_tolerance)
            if fixed_touchdown and np.any(exact & ~ground_contacts(feet, hard)):
                return np.inf
            return max(score, r._additional_pose_violation(pose, previous, frame))

        pose, checks, last_pose = None, [], None
        if frame == 0:
            pose = output[0].copy()
            modes[frame] = "initial_grounded_pose" if initial_pose is not None else "initial_omni"
        elif not soft.any() and violation(baseline[frame]) == 0:
            pose, modes[frame] = baseline[frame].copy(), "reuse_nominal_anchor_valid"
        if pose is None:
            if local is None:
                indices = []
                for side in (0, 1):
                    indices.extend(identify_leg(r.robot_model, np.asarray(r._balance_kinematics.foot_ids)[sides == side],
                                                baseline[0]).qpos_indices.tolist())
                local = np.array([int(np.flatnonzero(r.q_a_indices == i)[0]) for i in sorted(set(indices))], dtype=int)
            offsets = graded_xyz_offsets(list(r.laplacian_match_links), sides, goals, nominal_feet[frame],
                                         int(np.flatnonzero(soft)[0]) if soft.any() else -1, r.double_support.thigh_weight)
            lap, adjacency, points = contexts[frame].target_point_offsets(offsets)
            delta1 = previous[r.q_a_indices[local]] - baseline[max(0, frame - 1), r.q_a_indices[local]]
            delta2 = output[max(0, frame - 2), r.q_a_indices[local]] - baseline[max(0, frame - 2), r.q_a_indices[local]]
            temporal = LegCorrectionTarget(local, baseline[frame, r.q_a_indices[local]], delta1, delta2,
                                           r.smooth_leg.correction_velocity_weight, r.smooth_leg.correction_acceleration_weight)

            def check(candidate):
                nonlocal last_pose
                last_pose = candidate.copy()
                score = violation(candidate)
                _, feet = r._balance_kinematics.forward(candidate)
                checks.append(dict(iteration=len(checks) + 1, **anchored_pose_errors(feet, previous_feet, sides, target),
                                   violation=score, rates=r._rate_errors(candidate, previous, frame)))
                return score

            try:
                pose, _ = r.iterate(
                    q_locked=locked[frame], q_n=previous.copy(), q_t_last=previous, target_laplacian=lap,
                    adj_list=adjacency, obj_pts_local=points,
                    foot_sticking={"L_Toe": bool(hard[0]), "R_Toe": bool(hard[1])},
                    q_a_nominal=None if nominal is None else nominal[frame, r.q_a_indices],
                    w_nominal_tracking=r.w_nominal_tracking_init if original
                    else r.w_nominal_tracking_init * np.exp(-frame / r.nominal_tracking_tau),
                    n_iter=r.balance.ik_iterations, frame_idx=frame, balance_target=target, retain_best_feasible=True,
                    candidate_violation=check, leg_motion_target=r._leg_target_factory(frame, temporal),
                )
                if violation(pose) > 0:
                    raise RuntimeError("Committed pose failed ground/anchor/rate FK validation")
                modes[frame] = "ground_confirmed_transition_ik"
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                pose = None
                for candidate, name in ((baseline[frame], "fallback_nominal_anchor_valid"),
                                        (motion[frame], "fallback_planner_anchor_valid")):
                    if violation(candidate) == 0:
                        pose, modes[frame] = candidate.copy(), name
                        failures.append(dict(frame=frame, reason=str(exc), fallback=name))
                        break
                if pose is None:
                    prefix_com, prefix_feet = r._balance_kinematics.trajectory(output[:frame])
                    raise BalanceRefinementError(
                        f"Ground-confirmed transition IK failed at frame {frame}: {exc}; phase anchors and rates retained",
                        dict(qpos=output[:frame], qpos_before_balance=baseline[:frame], fps=fps,
                             failure_frame=frame, accepted_frames=frame, failed_nominal_pose=baseline[frame],
                             failed_planner_pose=motion[frame], failed_ik_pose=last_pose if last_pose is not None else np.full(r.nq, np.nan),
                             failed_ik_checks=json.dumps(checks), failed_foot_target=goals,
                             failed_contacts=requested[frame], failed_hard_sides=hard,
                             balance_contacts=actual_contacts[:frame], balance_com=prefix_com,
                             balance_feet_before=nominal_feet[:frame], balance_feet_after=prefix_feet,
                             balance_foot_sides=sides, balance_foot_links=np.asarray(list(r.foot_links)),
                             balance_anchor_positions=anchor_positions[:frame], balance_anchor_errors_xyz=anchor_errors[:frame],
                             balance_anchor_phase_starts=starts[:frame], balance_anchor_frame_modes=modes[:frame],
                             balance_converged=False),
                    ) from exc
        output[frame] = pose
        _, actual = r._balance_kinematics.forward(pose)
        actual_log[frame] = actual
        actual_contacts[frame] = ground_contacts(actual, requested[frame])
        checks_log[frame] = json.dumps(checks)
        for side in (0, 1):
            centre = actual[sides == side].mean(axis=0)
            correction_log[frame, side] = centre - centres[frame, side]
            if latch is not None:
                # Arm only after an accepted swing IK actually changed the foot.
                corrected = active[frame, side] and np.linalg.norm(correction_log[frame, side, :2]) > 1e-5
                latch.arm_swing(side, requested[frame, side], corrected)
                was_latched = side in latch.points
                latch.observe(side, frame, actual[sides == side], requested[frame, side], actual_contacts[frame, side])
                if side in latch.points:
                    phase_anchors[side] = latch.points[side]
                    phase_starts[side] = latch.starts[side]
                    latched_log[frame, side] = not was_latched
            if actual_contacts[frame, side] or (latch is not None and side in latch.points):
                if side not in phase_anchors:
                    phase_anchors[side], phase_starts[side] = actual[sides == side].copy(), frame
                anchor_positions[frame, side] = phase_anchors[side].mean(axis=0)
                anchor_errors[frame, side] = centre - anchor_positions[frame, side]
                starts[frame, side] = phase_starts[side]
            else:
                phase_anchors.pop(side, None)
                phase_starts.pop(side, None)
    com, feet = r._balance_kinematics.trajectory(output)
    distances = np.full(count, np.nan)
    for frame in np.flatnonzero(actual_contacts.any(axis=1)):
        try:
            polygon = sole_polygon(feet[frame, actual_contacts[frame, sides]], 0.)
            distances[frame] = outside_support(com[frame, :2], polygon)
        except ValueError:
            pass  # A line/point contact does not create a fictitious area hull.
    checked_errors = anchor_errors[..., :2] if getattr(r, "_execution_stance_xy_only", False) else anchor_errors
    okay = bool(np.all(np.abs(checked_errors[np.isfinite(checked_errors)]) <= r.balance.contact_tolerance * 1.1))
    if fixed_touchdown:
        okay = okay and bool(np.all(np.abs(anchor_errors[exact_log, :2]) <= TOUCHDOWN_XY_FK_PRECISION))
    actual_centres = np.stack([feet[:, sides == side].mean(axis=1) for side in (0, 1)], axis=1)
    goal_centres = np.stack([goals_log[:, sides == side].mean(axis=1) for side in (0, 1)], axis=1)
    tracking_errors = np.linalg.norm(actual_centres[:, :, :2] - goal_centres[:, :, :2], axis=2)
    tracking_ok = bool(not failures and np.all(tracking_errors[soft_log] <= r.smooth_leg.tracking_tolerance))
    metadata.update(
        balance_com=com, balance_feet_after=feet, balance_foot_targets=goals_log, balance_contacts=actual_contacts,
        balance_smooth_leg_paths_xy=paths, balance_smooth_leg_active=active,
        balance_smooth_leg_path_records=np.array([json.dumps(x) for x in records], dtype=str),
        balance_smooth_leg_failures=np.array([json.dumps(x) for x in failures], dtype=str),
        balance_anchor_positions=anchor_positions, balance_anchor_errors_xyz=anchor_errors,
        balance_anchor_phase_starts=starts, balance_anchor_frame_modes=modes, balance_anchor_hard_sides=hard_log,
        balance_anchor_ik_checks=np.asarray(checks_log), balance_anchor_ok=okay,
        balance_anchor_tolerance=r.balance.contact_tolerance, balance_anchor_validation_tolerance=r.balance.contact_tolerance * 1.1,
        balance_contact_deferred=requested & ~actual_contacts, balance_handoff_active=handoff,
        balance_execution_goals_xyz=goal_centres,
        balance_actual_corrections_xyz=correction_log, balance_current_support_distances=distances,
        balance_smooth_leg_errors_xy=tracking_errors, balance_smooth_leg_tracking_ok=tracking_ok,
        balance_com_hull_ds_preview_distances=metadata.get("balance_com_hull_ds_distances", distances.copy()),
        balance_com_hull_ds_distances=np.where(actual_contacts.all(axis=1), distances, np.nan),
        balance_converged=bool(metadata.get("balance_converged", False) and okay and not failures
                               and not (requested & ~actual_contacts).any()),
    )
    if fixed_touchdown:
        metadata.update(balance_anchor_policy="corrected_touchdown_xy_until_scheduled_liftoff",
                        balance_touchdown_xy_hard_sides=exact_log,
                        balance_touchdown_xy_latched=latched_log,
                        balance_anchor_xy_fk_precision=TOUCHDOWN_XY_FK_PRECISION,
                        balance_anchor_xy_max_error=float(np.max(np.abs(anchor_errors[exact_log, :2]))) if exact_log.any() else 0.)
    return output, metadata
