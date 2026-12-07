"""Separate final IK pass with immutable stance anchors through liftoff."""

import json
import logging
from dataclasses import dataclass, replace

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src.balance import BalanceRefinementError, BalanceTarget, contact_mask, foot_side
from holosoma_retargeting.src.balance_com_hull_double_support import graded_leg_offsets
from holosoma_retargeting.src.balance_com_hull_forward_center import center_metrics
from holosoma_retargeting.src.balance_leg_chain import identify_leg
from holosoma_retargeting.src.balance_smooth_leg_trajectory import (
    LegCorrectionTarget,
    SmoothLegRetargeter,
    plan_leg_paths,
)
from holosoma_retargeting.src.balance_source_offsets import source_anchor_error

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersistentAnchorConfig:
    tolerance: float = 0.001
    """Per-coordinate anchor tolerance, metres; nonlinear FK uses the existing 1.1 acceptance factor."""

    def __post_init__(self):
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("Persistent anchor tolerance must be positive and finite")


def anchored_pose_errors(feet, previous_feet, sides, target):
    """Raw nonlinear FK errors, in metres, for diagnostics and iterate selection."""
    if not np.isfinite(feet).all():
        return dict(anchor=np.inf, marker_xy=np.inf)
    marker_error = 0.0
    for side in (0, 1):
        if target.contacts[side] and not getattr(target, "stance_center_xy_only", False):
            mask = sides == side
            marker_error = max(marker_error, float(np.max(np.abs(feet[mask, :2] - previous_feet[mask, :2]))))
    return dict(anchor=float(source_anchor_error(feet, sides, target)), marker_xy=marker_error)


def anchored_pose_violation(feet, previous_feet, sides, target, tolerance, marker_tolerance):
    """Dimensionless excess; zero iff both existing FK acceptance limits hold."""
    errors = anchored_pose_errors(feet, previous_feet, sides, target)
    score = max(0.0, errors["anchor"] / (tolerance * 1.1) - 1, errors["marker_xy"] / (marker_tolerance * 1.1) - 1)
    if getattr(target, "exact_stance_center_xy", False):
        from holosoma_retargeting.src.touchdown_anchor import TOUCHDOWN_XY_FK_PRECISION, touchdown_xy_error

        score = max(score, touchdown_xy_error(feet, sides, target) / TOUCHDOWN_XY_FK_PRECISION - 1)
    return score


def anchored_pose_valid(feet, previous_feet, sides, target, tolerance, marker_tolerance):
    """Absolute phase anchor plus original per-frame marker XY/yaw window."""
    return anchored_pose_violation(feet, previous_feet, sides, target, tolerance, marker_tolerance) == 0.0


class PersistentAnchorRetargeter(SmoothLegRetargeter):
    def __init__(self, *args, anchor_config=None, **kwargs):
        self.anchor_config = anchor_config or PersistentAnchorConfig()
        if kwargs.get("balance") is not None:
            kwargs["balance"] = replace(kwargs["balance"], contact_tolerance=self.anchor_config.tolerance)
        super().__init__(*args, **kwargs)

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
            nominal_feet, planned_feet, sides, contacts, changed,
            metadata.get("balance_com_hull_ds_fallback_frames", np.zeros(len(motion), dtype=bool)),
            self.balance.fps, self.smooth_leg,
        )
        output = baseline.copy()
        anchors, starts, failures = {}, {}, []
        anchor_log = np.full((len(motion), 2, 3), np.nan)
        anchor_error = np.full_like(anchor_log, np.nan)
        anchor_starts = np.full((len(motion), 2), -1, dtype=int)
        hard_log = np.zeros((len(motion), 2), dtype=bool)
        modes = np.full(len(motion), "", dtype="U48")
        errors = np.full((len(motion), 2), np.nan)
        goals_log = nominal_feet.copy()
        ik_check_log = ["[]"] * len(motion)
        local = None

        for frame in range(len(motion)):
            for side in (0, 1):
                if not contacts[frame, side]:
                    anchors.pop(side, None)
                    starts.pop(side, None)
            previous = output[max(0, frame - 1)].copy()
            _, previous_feet = self._balance_kinematics.forward(previous)
            goals = nominal_feet[frame].copy()
            hard = np.array([bool(contacts[frame, side] and side in anchors) for side in (0, 1)])
            new_contact = contacts[frame] & ~hard
            soft = active[frame] & ~hard
            for side in (0, 1):
                mask = sides == side
                if hard[side]:
                    # This phase anchor is never updated from planner/fallback.
                    goals[mask] += anchors[side].mean(axis=0) - goals[mask].mean(axis=0)
                    goals[mask, 2] = anchors[side][:, 2]
                elif active[frame, side]:
                    goals[mask, :2] += paths[frame, side] - goals[mask, :2].mean(axis=0)
            target = BalanceTarget(
                None, goals, hard, track_swing=False, soft_xy_sides=soft,
                landing_z_sides=new_contact, relative_stance=True, fixed_stance_center=True,
            )
            hard_log[frame] = hard
            goals_log[frame] = goals

            def valid(pose):
                if not np.isfinite(pose).all():
                    return False, None
                _, points = self._balance_kinematics.forward(pose)
                okay = anchored_pose_valid(
                    points, previous_feet, sides, target, self.balance.contact_tolerance,
                    self.foot_sticking_tolerance,
                )
                extra = getattr(self, "_additional_pose_violation", None)
                return okay and (extra is None or extra(pose, previous, frame) == 0.0), points

            pose, actual = None, None
            if frame == 0 or not contacts[frame].any():
                okay, points = valid(baseline[frame])
                if frame == 0 or okay:
                    pose, actual = baseline[frame].copy(), points
                    modes[frame] = "initial_omni" if frame == 0 else "flight_omni"
            elif not active[frame].any():
                # Reuse THIS frame only if it already respects the old anchor;
                # an inactive path is never permission to reset the anchor.
                for candidate, name in ((baseline[frame], "reuse_nominal_anchor_valid"),
                                        (motion[frame], "reuse_planner_anchor_valid")):
                    okay, points = valid(candidate)
                    if okay:
                        pose, actual, modes[frame] = candidate.copy(), points, name
                        break

            if pose is None:
                ik_checks = []
                last_ik_pose = None

                def candidate_violation(candidate):
                    nonlocal last_ik_pose
                    last_ik_pose = candidate.copy()
                    _, feet = self._balance_kinematics.forward(candidate)
                    error = anchored_pose_errors(feet, previous_feet, sides, target)
                    violation = anchored_pose_violation(
                        feet, previous_feet, sides, target,
                        self.balance.contact_tolerance, self.foot_sticking_tolerance,
                    )
                    extra = getattr(self, "_additional_pose_violation", None)
                    rate_violation = 0.0 if extra is None else extra(candidate, previous, frame)
                    violation = max(violation, rate_violation)
                    ik_checks.append(dict(iteration=len(ik_checks) + 1, **error, violation=violation,
                                          additional_violation=rate_violation))
                    return violation

                if local is None:
                    indices = []
                    for side in (0, 1):
                        chain = identify_leg(
                            self.robot_model, np.asarray(self._balance_kinematics.foot_ids)[sides == side], baseline[0]
                        )
                        indices.extend(chain.qpos_indices.tolist())
                    local = np.array(
                        [int(np.flatnonzero(self.q_a_indices == index)[0]) for index in sorted(set(indices))], dtype=int
                    )
                offsets = graded_leg_offsets(
                    list(self.laplacian_match_links), sides, goals, nominal_feet[frame],
                    int(np.flatnonzero(soft)[0]) if soft.any() else -1, self.double_support.thigh_weight,
                )
                lap, adjacency, points = contexts[frame].target_point_offsets(offsets)
                delta1 = previous[self.q_a_indices[local]] - baseline[max(0, frame - 1), self.q_a_indices[local]]
                delta2 = output[max(0, frame - 2), self.q_a_indices[local]] - baseline[max(0, frame - 2), self.q_a_indices[local]]
                temporal = LegCorrectionTarget(
                    local, baseline[frame, self.q_a_indices[local]], delta1, delta2,
                    self.smooth_leg.correction_velocity_weight, self.smooth_leg.correction_acceleration_weight,
                )
                factory = getattr(self, "_leg_target_factory", None)
                if factory is not None:
                    temporal = factory(frame, temporal)
                try:
                    pose, _ = self.iterate(
                        q_locked=locked[frame], q_n=previous.copy(), q_t_last=previous,
                        target_laplacian=lap, adj_list=adjacency, obj_pts_local=points,
                        foot_sticking={"L_Toe": bool(contacts[frame, 0]), "R_Toe": bool(contacts[frame, 1])},
                        q_a_nominal=None if nominal is None else nominal[frame, self.q_a_indices],
                        w_nominal_tracking=self.w_nominal_tracking_init if original
                        else self.w_nominal_tracking_init * np.exp(-frame / self.nominal_tracking_tau),
                        n_iter=self.balance.ik_iterations, frame_idx=frame, balance_target=target,
                        retain_best_feasible=True, leg_motion_target=temporal if len(local) else None,
                        candidate_violation=candidate_violation,
                    )
                    ik_check_log[frame] = json.dumps(ik_checks)
                    okay, actual = valid(pose)
                    if not okay:
                        raise RuntimeError(
                            f"Persistent anchor FK validation failed: {anchored_pose_errors(actual, previous_feet, sides, target)}"
                        )
                    modes[frame] = "persistent_anchor_ik"
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    ik_check_log[frame] = json.dumps(ik_checks)
                    pose = None
                    for candidate, name in ((baseline[frame], "fallback_nominal_anchor_valid"),
                                            (motion[frame], "fallback_planner_anchor_valid")):
                        okay, points = valid(candidate)
                        if okay:
                            pose, actual, modes[frame] = candidate.copy(), points, name
                            failures.append(dict(frame=frame, reason=str(exc), fallback=name))
                            LOGGER.warning("PERSISTENT-ANCHOR frame=%d: %s; %s", frame, exc, name)
                            break
                    if pose is None:
                        # No previous-pose copy, no anchor rebase, no invalid
                        # full-motion output disguised as an accepted result.
                        prefix_com, prefix_feet = self._balance_kinematics.trajectory(output[:frame])
                        diagnostics = dict(
                            qpos=output[:frame].copy(), qpos_before_balance=baseline[:frame].copy(),
                            fps=self.balance.fps, failure_frame=frame, accepted_frames=frame,
                            failed_nominal_pose=baseline[frame], failed_planner_pose=motion[frame],
                            failed_ik_pose=last_ik_pose if last_ik_pose is not None else np.full_like(previous, np.nan),
                            failed_ik_checks=json.dumps(ik_checks), failed_foot_target=goals,
                            failed_contacts=contacts[frame], failed_hard_sides=hard,
                            balance_contacts=contacts[:frame], balance_foot_sides=sides,
                            balance_foot_links=np.asarray(list(self.foot_links)),
                            balance_com=prefix_com, balance_feet_before=nominal_feet[:frame],
                            balance_feet_after=prefix_feet, balance_foot_targets=goals_log[:frame],
                            balance_anchor_positions=anchor_log[:frame], balance_anchor_errors_xyz=anchor_error[:frame],
                            balance_anchor_phase_starts=anchor_starts[:frame], balance_anchor_hard_sides=hard_log[:frame],
                            balance_anchor_frame_modes=modes[:frame],
                            balance_anchor_ik_checks=np.asarray(ik_check_log[:frame]),
                            balance_anchor_tolerance=self.balance.contact_tolerance, balance_converged=False,
                        )
                        raise BalanceRefinementError(
                            f"Persistent anchor cannot be maintained at frame {frame}: {exc}. "
                            "Same-frame fallbacks rejected; phase anchors unchanged; accepted prefix retained.", diagnostics,
                        ) from exc

            output[frame] = pose
            for side in (0, 1):
                if not contacts[frame, side]:
                    continue
                if side not in anchors:
                    anchors[side] = actual[sides == side].copy()
                    starts[side] = frame
                centre = actual[sides == side].mean(axis=0)
                anchor_log[frame, side] = anchors[side].mean(axis=0)
                anchor_error[frame, side] = centre - anchor_log[frame, side]
                anchor_starts[frame, side] = starts[side]
                if active[frame, side]:
                    errors[frame, side] = np.linalg.norm(centre[:2] - paths[frame, side])

        com, feet = self._balance_kinematics.trajectory(output)
        distances = np.full(len(output), np.nan)
        center_errors = np.full(len(output), np.nan)
        for frame in np.flatnonzero(contacts.all(axis=1)):
            metric = center_metrics(com[frame], feet[frame], self.forward_center)
            distances[frame], center_errors[frame] = metric["distance"], metric["center_error"]
        touchdown_distances = np.array([
            center_metrics(com[json.loads(event)["touchdown"]], feet[json.loads(event)["touchdown"]], self.forward_center)["distance"]
            for event in metadata.get("balance_com_hull_events", [])
        ])
        tracking = errors[np.isfinite(errors)]
        tracking_ok = bool(not failures and np.all(tracking <= self.smooth_leg.tracking_tolerance))
        anchor_ok = bool(np.all(np.abs(anchor_error[np.isfinite(anchor_error)]) <= self.balance.contact_tolerance * 1.1))
        finite_errors = np.abs(anchor_error[np.isfinite(anchor_error)])
        LOGGER.info(
            "PERSISTENT-ANCHOR complete: frames=%d, max centre error per coordinate=%.6f m, anchor_ok=%s",
            len(output), float(finite_errors.max()) if finite_errors.size else 0.0, anchor_ok,
        )
        metadata.update(
            balance_com=com, balance_feet_after=feet, balance_foot_targets=goals_log,
            balance_frame_flow="original_omni_then_foot_plans_then_persistent_stance_anchor_ik",
            balance_smooth_leg_paths_xy=paths, balance_smooth_leg_active=active,
            balance_smooth_leg_path_records=np.array([json.dumps(record) for record in records], dtype=str),
            balance_smooth_leg_errors_xy=errors, balance_smooth_leg_tracking_ok=tracking_ok,
            balance_smooth_leg_touchdown_distances=touchdown_distances,
            balance_smooth_leg_failures=np.array([json.dumps(failure) for failure in failures], dtype=str),
            balance_com_hull_ds_distances=distances, balance_com_hull_ds_center_errors=center_errors,
            balance_com_hull_touchdown_distances_after_ds=touchdown_distances,
            balance_anchor_positions=anchor_log, balance_anchor_errors_xyz=anchor_error,
            balance_anchor_phase_starts=anchor_starts, balance_anchor_hard_sides=hard_log,
            balance_anchor_frame_modes=modes, balance_anchor_ok=anchor_ok,
            balance_anchor_ik_checks=np.asarray(ik_check_log),
            balance_anchor_tolerance=self.balance.contact_tolerance,
            balance_anchor_validation_tolerance=self.balance.contact_tolerance * 1.1,
            balance_smooth_leg_validation="persistent_phase_anchor_FK_not_dynamic_balance_certificate",
            balance_converged=anchor_ok and tracking_ok
            and bool(np.all(distances[np.isfinite(distances)] <= self.com_hull.containment_tolerance))
            and bool(np.all(touchdown_distances <= self.com_hull.containment_tolerance)),
        )
        return output, metadata
