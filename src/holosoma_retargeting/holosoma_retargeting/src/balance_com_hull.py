"""Separate offline pass: nominal Omni -> touchdown CoM/hull scan -> future-foot edits."""

import json
import logging
from dataclasses import dataclass, replace

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src.balance import (
    BalanceTarget,
    contact_mask,
    foot_side,
    outside_support,
    project_support,
    sole_polygon,
)
from holosoma_retargeting.src.balance_source_offsets import (
    graded_source_offsets,
    hold_planted_source_offsets,
    source_anchor_error,
)
from holosoma_retargeting.src.foot_placement_overlay import contact_phases
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CoMHullConfig:
    max_iterations: int = 10
    lead_frames: int = 10
    max_shift: float = 0.30
    trust_radius: float = 0.05
    fd_step: float = 0.001
    containment_tolerance: float = 0.001
    shift_weight: float = 0.001

    def __post_init__(self):
        if not 1 <= self.max_iterations <= 10 or self.lead_frames < 1:
            raise ValueError("Use 1..10 SOCP iterations and a positive lead window")
        if any(
            not np.isfinite(value) or value <= 0
            for value in (
                self.max_shift,
                self.trust_radius,
                self.fd_step,
                self.containment_tolerance,
                self.shift_weight,
            )
        ):
            raise ValueError("CoM hull parameters must be finite and positive")


def hull_residual(point, stance_points, landing_points, shift):
    """Smallest convex XY polygon enclosing current stance and translated landing sole."""
    moved = landing_points.copy()
    moved[:, :2] += shift
    polygon = sole_polygon(np.vstack([stance_points, moved]), 0.0)
    return np.asarray(point)[:2] - project_support(np.asarray(point)[:2], polygon)


def find_foot_shift(point, stance_points, landing_points, cfg):
    """Sequential SOCP in two variables; no VHIP, DCM, or inflated hull."""
    shift = np.zeros(2)
    radius = cfg.trust_radius
    records = []

    def evaluate(position):
        residual = hull_residual(point, stance_points, landing_points, position)
        return residual, float(residual @ residual + cfg.shift_weight * (position @ position))

    residual, score = evaluate(shift)
    if np.linalg.norm(residual) <= cfg.containment_tolerance:
        return shift, records
    # The nearest hull edge may belong only to the fixed stance foot, making
    # the local derivative in s exactly zero. Seed a second, genuinely scored
    # candidate toward the CoM rather than declaring that plateau optimal.
    seed = np.asarray(point)[:2] - landing_points[:, :2].mean(axis=0)
    seed *= min(1.0, cfg.max_shift / max(np.linalg.norm(seed), 1e-12))
    seed_residual, seed_score = evaluate(seed)
    if seed_score < score:
        shift, residual, score = seed.copy(), seed_residual, seed_score
    for iteration in range(cfg.max_iterations):
        jacobian = np.zeros((2, 2))
        for axis in (0, 1):
            perturb = np.eye(2)[axis] * cfg.fd_step
            jacobian[:, axis] = (evaluate(shift + perturb)[0] - evaluate(shift - perturb)[0]) / (2 * cfg.fd_step)
        delta = cp.Variable(2)
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(residual + jacobian @ delta) + cfg.shift_weight * cp.sum_squares(shift + delta)),
            [cp.norm(shift + delta) <= cfg.max_shift, cp.norm(delta) <= radius],
        )
        accepted = False
        try:
            problem.solve(solver=cp.CLARABEL)
            status = str(problem.status)
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and delta.value is not None:
                trial = shift + np.asarray(delta.value)
                if np.isfinite(trial).all() and np.linalg.norm(trial) <= cfg.max_shift + 1e-6:
                    trial_residual, trial_score = evaluate(trial)
                    if trial_score < score:
                        shift, residual, score = trial, trial_residual, trial_score
                        accepted = True
        except cp.error.SolverError as exc:
            status = str(exc)
        if not accepted:
            radius = max(1e-5, radius / 2)
        records.append(
            dict(
                iteration=iteration + 1,
                status=status,
                accepted=accepted,
                shift=shift.tolist(),
                distance=float(np.linalg.norm(residual)),
                objective=score,
            )
        )
    return shift, records


def touchdown_events(contacts):
    """Only a new landing with another stance foot in the preceding frame."""
    return [
        (t, side, 1 - side)
        for t in range(1, len(contacts))
        for side in (0, 1)
        if contacts[t, side] and not contacts[t - 1, side] and contacts[t - 1, 1 - side]
    ]


def touchdown_distance(com, feet):
    return outside_support(com[:2], sole_polygon(feet, 0.0))


class CoMHullRetargeter(InteractionMeshRetargeter):
    def __init__(self, *args, com_hull=None, **kwargs):
        self.com_hull = com_hull or CoMHullConfig()
        # The inherited dispatcher must perform nominal Omni over the whole clip
        # before this subclass's refinement. It must NOT run the sequential flow.
        kwargs["balance"] = replace(
            kwargs["balance"], enable=True, placement_optimizer="qp", ik_target_mode="source_mesh"
        )
        super().__init__(*args, **kwargs)

    def _execute_event(
        self,
        motion,
        contexts,
        contacts,
        locked,
        nominal,
        original,
        touchdown,
        side,
        begin,
        stance_end,
        end,
        shift,
        phase_ids,
        phase_anchors,
    ):
        """Private transaction. Failed event never overwrites the output motion."""
        trial = motion.copy()
        _, original_feet = self._balance_kinematics.trajectory(motion)
        sides = np.array([foot_side(name) for name in self.foot_links])
        anchors = {key: value.copy() for key, value in phase_anchors.items()}
        goals_log = {}
        for frame in range(begin, end + 1):
            previous = trial[frame - 1] if frame else motion[frame]
            goals = original_feet[frame].copy()
            hard = contacts[frame].copy()
            soft = np.zeros(2, dtype=bool)
            landing = np.zeros(2, dtype=bool)
            ramp = np.clip((frame - (touchdown - self.com_hull.lead_frames) + 1) / self.com_hull.lead_frames, 0, 1)
            if frame > stance_end:
                ramp = max(0.0, 1 - (frame - stance_end) / (end - stance_end))
            displacement = ramp * shift
            if frame < touchdown or frame > stance_end:
                goals[sides == side, :2] += displacement
                soft[side] = True
            elif frame == touchdown:
                goals[sides == side, :2] += shift
                hard[side] = False
                soft[side] = landing[side] = True
            for support_side in (0, 1):
                if hard[support_side]:
                    phase = phase_ids[frame, support_side]
                    # Keep the phase centre while following nominal sole yaw.
                    reference = anchors[phase]
                    mask = sides == support_side
                    goals[mask] += reference.mean(axis=0) - goals[mask].mean(axis=0)
                    goals[mask, 2] = reference[:, 2]
            offsets = graded_source_offsets(
                list(self.laplacian_match_links),
                side if soft[side] else -1,
                displacement,
                hard,
                self.balance.leg_stance_shift_ratio,
            )
            for support_side in (0, 1):
                if hard[support_side]:
                    mask = sides == support_side
                    offset = goals[mask, :2].mean(axis=0) - original_feet[frame, mask, :2].mean(axis=0)
                    offsets = hold_planted_source_offsets(
                        offsets, list(self.laplacian_match_links), support_side, offset
                    )
            lap, adjacency, points = contexts[frame].target_point_offsets(offsets)
            align_ground = getattr(self, "_align_landing_goals", None)
            if align_ground is not None and landing.any():
                goals = align_ground(goals, landing)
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
            try:
                pose, _ = self.iterate(
                    q_locked=locked[frame],
                    q_n=motion[frame].copy(),
                    q_t_last=previous.copy(),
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
                )
                _, actual = self._balance_kinematics.forward(pose)
                support = getattr(self, "_current_support_contacts", None)
                required = hard | landing
                if support is not None and np.any(required & ~support(actual, required)):
                    raise RuntimeError("Current support rejected: a participating foot has no ground witness")
                error = source_anchor_error(actual, sides, target)
                if (
                    not np.isfinite(pose).all()
                    or not np.isfinite(actual).all()
                    or error > self.balance.contact_tolerance * 1.1
                ):
                    raise RuntimeError(f"FK anchor error={error:.6f} m")
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                raise RuntimeError(f"IK frame {frame}: {exc}") from exc
            trial[frame] = pose
            goals_log[frame] = goals.copy()
            if frame == touchdown:
                anchors[phase_ids[frame, side]] = actual[sides == side].copy()
        return trial, anchors, goals_log

    def _refine_balance(self, motion, contexts, sequences, locked, nominal, original, **kwargs):
        del kwargs
        cfg = self.com_hull
        contacts = contact_mask(sequences)
        nominal_motion = motion.copy()
        nominal_com, nominal_feet = self._balance_kinematics.trajectory(motion)
        com, feet = nominal_com.copy(), nominal_feet.copy()
        sides = np.array([foot_side(name) for name in self.foot_links])
        phases = contact_phases(contacts)
        phase_ids = np.full((len(motion), 2), -1, dtype=int)
        anchors = {}
        for index, (side, start, stop) in enumerate(phases):
            phase_ids[start : stop + 1, side] = index
            anchors[index] = feet[start, sides == side].copy()
        events = []
        targets = feet.copy()
        changed = np.zeros(len(motion), dtype=bool)
        rejected = np.zeros(len(motion), dtype=bool)
        for touchdown, side, stance_side in touchdown_events(contacts):
            # The hull is a geometric combination of old stance + future sole.
            # It is not certified as physical support if the old foot lifts at T.
            stance = feet[touchdown - 1, sides == stance_side].copy()
            landing = feet[touchdown, sides == side].copy()
            support = getattr(self, "_current_support_contacts", None)
            if support is not None and not support(feet[touchdown - 1], contacts[touchdown - 1])[stance_side]:
                events.append(dict(touchdown=touchdown, side=side, accepted=False,
                                   reason="no_ground_witness_for_current_stance", ik_frames=[]))
                continue
            before = float(np.linalg.norm(hull_residual(com[touchdown], stance, landing, np.zeros(2))))
            event = dict(
                touchdown=touchdown,
                side=side,
                initial_distance=before,
                accepted=False,
                reason="already_inside",
                ik_frames=[],
            )
            if before <= cfg.containment_tolerance:
                events.append(event)
                continue
            shift, history = find_foot_shift(com[touchdown], stance, landing, cfg)
            event.update(
                shift=shift.tolist(),
                geometry_history=history,
                planned_distance=float(np.linalg.norm(hull_residual(com[touchdown], stance, landing, shift))),
            )
            if np.linalg.norm(shift) <= 1e-7:
                event["reason"] = "no_improving_geometric_shift"
                events.append(event)
                continue
            lift = touchdown - 1
            while lift > 0 and not contacts[lift - 1, side]:
                lift -= 1
            begin = max(1, lift, touchdown - cfg.lead_frames)
            index = phase_ids[touchdown, side]
            stance_end = phases[index][2]
            next_same = min(
                (start for foot, start, _ in phases if foot == side and start > stance_end), default=len(motion)
            )
            end = min(len(motion) - 1, stance_end + cfg.lead_frames, next_same - 1)
            event["ik_frames"] = [begin, end]
            LOGGER.info(
                "COM-HULL touchdown=%d side=%d distance=%.6f shift=%s IK=%d..%d",
                touchdown,
                side,
                before,
                shift,
                begin,
                end,
            )
            try:
                trial, new_anchors, new_targets = self._execute_event(
                    motion,
                    contexts,
                    contacts,
                    locked,
                    nominal,
                    original,
                    touchdown,
                    side,
                    begin,
                    stance_end,
                    end,
                    shift,
                    phase_ids,
                    anchors,
                )
                trial_com, trial_feet = self._balance_kinematics.trajectory(trial)
                # Actual post-IK CoM and both actual feet, not model-only targets.
                distance = touchdown_distance(trial_com[touchdown], trial_feet[touchdown])
                baseline_actual = touchdown_distance(com[touchdown], feet[touchdown])
                event.update(actual_distance=distance, baseline_actual_distance=baseline_actual)
                if distance >= baseline_actual - 1e-7 and distance > cfg.containment_tolerance:
                    raise RuntimeError("post-IK CoM/hull distance did not improve")
                for previous_event in events:
                    if previous_event["accepted"]:
                        earlier = previous_event["touchdown"]
                        if touchdown_distance(trial_com[earlier], trial_feet[earlier]) > (
                            previous_event["actual_distance"] + cfg.containment_tolerance
                        ):
                            raise RuntimeError(f"candidate worsens previously accepted touchdown {earlier}")
                motion, com, feet, anchors = trial, trial_com, trial_feet, new_anchors
                for frame, goal in new_targets.items():
                    targets[frame] = goal
                changed[begin : end + 1] = True
                event.update(
                    accepted=True,
                    reason="contained" if distance <= cfg.containment_tolerance else "improved_not_contained",
                )
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                event["reason"] = str(exc)
                rejected[touchdown] = True
                LOGGER.warning("COM-HULL touchdown=%d rejected: %s; keeping existing segment", touchdown, exc)
            events.append(event)
        return motion, dict(
            qpos_before_balance=nominal_motion,
            qpos_before_balance_kind="omni_nominal",
            balance_frame_flow="nominal_omni_then_touchdown_com_hull_scan",
            balance_optimizer="socp_com_hull",
            balance_com=com,
            balance_feet_before=nominal_feet,
            balance_feet_after=feet,
            balance_foot_sides=sides,
            balance_contacts=contacts,
            balance_foot_targets=targets,
            balance_support_margin=0.0,
            balance_xcom_support_padding=0.0,
            balance_xcom_trigger_threshold=0.0,
            balance_ground_height=self.balance.ground_height,
            balance_com_hull_events=np.asarray([json.dumps(event) for event in events], dtype=str),
            balance_com_hull_changed_frames=changed,
            balance_com_hull_rejected_touchdowns=rejected,
            balance_com_hull_max_shift=cfg.max_shift,
            balance_com_hull_lead_frames=cfg.lead_frames,
            balance_com_hull_target="smallest_convex_hull_of_old_stance_and_next_sole_XY",
            balance_converged=all(event["reason"] in ("already_inside", "contained") for event in events),
            balance_validation_scope="geometric_CoM_only_not_dynamic_balance",
        )
