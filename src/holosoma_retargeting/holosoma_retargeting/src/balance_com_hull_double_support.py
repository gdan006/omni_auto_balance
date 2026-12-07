"""Opt-in double-support correction after the existing touchdown CoM/hull pass."""

import json
import logging
from dataclasses import dataclass, replace

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src.balance import BalanceTarget, contact_mask, foot_side
from holosoma_retargeting.src.balance_com_hull import CoMHullRetargeter, find_foot_shift, touchdown_distance
from holosoma_retargeting.src.balance_source_offsets import source_anchor_error
from holosoma_retargeting.src.foot_placement_overlay import contact_phases

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DoubleSupportConfig:
    max_attempts: int = 10
    release_frames: int = 10
    thigh_weight: float = 0.10

    def __post_init__(self):
        if not 1 <= self.max_attempts <= 10 or self.release_frames < 1:
            raise ValueError("Use 1..10 alternating attempts and a positive release window")
        if not np.isfinite(self.thigh_weight) or not 0 <= self.thigh_weight <= 0.35:
            raise ValueError("Thigh weight must be between 0 and the knee weight 0.35")


def preferred_side(contacts, frame):
    """Move the foot that leaves contact first; preserve the longer-lasting support."""
    ends = []
    for side in (0, 1):
        upcoming = np.flatnonzero(~contacts[frame + 1 :, side])
        ends.append(frame + 1 + int(upcoming[0]) if len(upcoming) else len(contacts))
    return int(np.argmin(ends))


def graded_leg_offsets(names, sides, goals, reference_feet, moving_side, thigh_weight):
    """Foot -> ankle -> knee -> thigh targets; torso and source data stay intact."""
    delta = np.array([(goals[sides == side, :2] - reference_feet[sides == side, :2]).mean(axis=0) for side in (0, 1)])
    result = np.zeros((len(names), 3))
    for index, name in enumerate(names):
        name = name.lower()
        side = 0 if name.startswith(("left", "l_")) else 1 if name.startswith(("right", "r_")) else -1
        if side < 0:
            continue
        if "toe" in name or "foot" in name:
            weight = 1.0
        elif "ankle" in name:
            weight = 0.8 if side == moving_side else 1.0
        elif "knee" in name or name in ("leftleg", "rightleg"):
            weight = 0.35
        elif any(part in name for part in ("thigh", "upleg", "hip")):
            weight = thigh_weight
        else:
            weight = 0.0
        result[index, :2] = weight * delta[side]
    return result


class CoMHullDoubleSupportRetargeter(CoMHullRetargeter):
    def __init__(self, *args, double_support=None, **kwargs):
        self.double_support = double_support or DoubleSupportConfig()
        super().__init__(*args, **kwargs)

    def _ds_solve_pose(
        self,
        frame,
        seed,
        previous,
        goals,
        hard,
        soft,
        reference,
        contexts,
        contacts,
        locked,
        nominal,
        original,
        moving_side,
    ):
        sides = np.array([foot_side(name) for name in self.foot_links])
        offsets = graded_leg_offsets(
            list(self.laplacian_match_links), sides, goals, reference, moving_side, self.double_support.thigh_weight
        )
        lap, adjacency, points = contexts[frame].target_point_offsets(offsets)
        target = BalanceTarget(
            None,
            goals,
            hard,
            track_swing=False,
            soft_xy_sides=soft,
            landing_z_sides=soft & contacts[frame],
            relative_stance=True,
            fixed_stance_center=True,
        )
        pose, _ = self.iterate(
            q_locked=locked[frame],
            q_n=seed.copy(),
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
        com, feet = self._balance_kinematics.forward(pose)
        error = source_anchor_error(feet, sides, target)
        if not np.isfinite(pose).all() or not np.isfinite(com).all() or not np.isfinite(feet).all():
            raise RuntimeError("nonfinite IK/FK output")
        if error > self.balance.contact_tolerance * 1.1:
            raise RuntimeError(f"anchor/sole-height error={error:.6f} m")
        support = getattr(self, "_current_support_contacts", None)
        if support is not None and np.any(contacts[frame] & ~support(feet, contacts[frame])):
            raise RuntimeError("Current support rejected: a participating foot has no ground witness")
        return pose, com, feet

    def _ds_propagate(
        self,
        motion,
        feet,
        frame,
        pose,
        new_feet,
        reference,
        contexts,
        contacts,
        locked,
        nominal,
        original,
        phases,
        phase_ids,
        *,
        fallback_motion=None,
        accepted_frames=None,
        failures=None,
        successful_frames=None,
    ):
        """Keep successful frames; a failed frame uses nominal Omni or an earlier accepted pose."""
        fallback_motion = motion if fallback_motion is None else fallback_motion
        accepted_frames = np.zeros(len(motion), dtype=bool) if accepted_frames is None else accepted_frames
        failures = [] if failures is None else failures
        successful_frames = [] if successful_frames is None else successful_frames
        sides = np.array([foot_side(name) for name in self.foot_links])
        plans = {}
        end = frame
        for side in (0, 1):
            phase = phase_ids[frame, side]
            stop = phases[phase][2]
            next_contact = min(
                (start for foot, start, _ in phases if foot == side and start > stop), default=len(motion)
            )
            release_end = min(len(motion) - 1, stop + self.double_support.release_frames, next_contact - 1)
            mask = sides == side
            # Release the offset at liftoff, including any nominal centre drift
            # prevented while this foot was anchored during the contact phase.
            delta = new_feet[mask, :2].mean(axis=0) - feet[stop, mask, :2].mean(axis=0)
            plans[side] = (phase, stop, release_end, new_feet[mask].copy(), delta)
            end = max(end, stop)
            if np.linalg.norm(delta) > 1e-7:
                end = max(end, release_end)
        trial = motion.copy()
        trial[frame] = pose
        successful_frames.append(frame)
        goal_log = {frame: new_feet.copy()}
        other_anchors = {}
        for k in range(frame + 1, end + 1):
            goals = feet[k].copy()
            hard = contacts[k].copy()
            soft = np.zeros(2, dtype=bool)
            for side in (0, 1):
                mask = sides == side
                phase, stop, release_end, anchor, delta = plans[side]
                if phase_ids[k, side] == phase:
                    goals[mask] += anchor.mean(axis=0) - goals[mask].mean(axis=0)
                    goals[mask, 2] = anchor[:, 2]
                elif stop < k <= release_end and np.linalg.norm(delta) > 1e-7:
                    fraction = max(0.0, 1 - (k - stop) / (release_end - stop))
                    goals[mask, :2] += fraction * delta
                    hard[side] = False
                    soft[side] = True
                elif hard[side]:
                    new_phase = phase_ids[k, side]
                    anchor = other_anchors.setdefault(new_phase, feet[phases[new_phase][1], mask].copy())
                    goals[mask] += anchor.mean(axis=0) - goals[mask].mean(axis=0)
                    goals[mask, 2] = anchor[:, 2]
            try:
                trial[k], _, _ = self._ds_solve_pose(
                    k,
                    motion[k],
                    trial[k - 1],
                    goals,
                    hard,
                    soft,
                    reference[k],
                    contexts,
                    contacts,
                    locked,
                    nominal,
                    original,
                    int(np.flatnonzero(soft)[0]) if soft.any() else -1,
                )
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                keep_accepted = bool(accepted_frames[k])
                trial[k] = motion[k].copy() if keep_accepted else fallback_motion[k].copy()
                _, fallback_feet = self._balance_kinematics.forward(trial[k])
                goal_log[k] = fallback_feet.copy()
                failures.append(
                    dict(
                        frame=k,
                        reason=str(exc),
                        fallback="previously_accepted_pose" if keep_accepted else "original_omni",
                    )
                )
                LOGGER.warning(
                    "COM-HULL-DS propagation frame=%d failed: %s; using %s, earlier successful frames retained",
                    k,
                    exc,
                    failures[-1]["fallback"],
                )
                continue
            successful_frames.append(k)
            goal_log[k] = goals
        return trial, goal_log, end

    def _refine_double_support(self, motion, metadata, contexts, sequences, locked, nominal, original):
        contacts = contact_mask(sequences)
        reference = metadata["balance_feet_before"].copy()
        com, feet = self._balance_kinematics.trajectory(motion)
        sides = np.array([foot_side(name) for name in self.foot_links])
        phases = contact_phases(contacts)
        phase_ids = np.full((len(motion), 2), -1, dtype=int)
        origins = {}
        for index, (side, start, stop) in enumerate(phases):
            phase_ids[start : stop + 1, side] = index
            origins[index] = feet[start, sides == side, :2].mean(axis=0).copy()
        events = []
        changed = np.zeros(len(motion), dtype=bool)
        accepted_frames = np.asarray(metadata.get("balance_com_hull_changed_frames", changed), dtype=bool).copy()
        nominal_omni = np.asarray(metadata.get("qpos_before_balance", motion)).copy()
        fallback_frames = np.zeros(len(motion), dtype=bool)
        propagation_failures = []
        triggered = np.zeros(len(motion), dtype=bool)
        solver_cfg = replace(self.com_hull, max_iterations=1)
        tolerance = self.com_hull.containment_tolerance
        for frame in np.flatnonzero(contacts.all(axis=1)):
            frame = int(frame)
            before = touchdown_distance(com[frame], feet[frame])
            if before <= tolerance:
                continue
            triggered[frame] = True
            priority = preferred_side(contacts, frame)
            event = dict(frame=frame, priority_side=priority, initial_distance=before, accepted=False, attempts=[])
            best_pose, best_com, best_feet = motion[frame].copy(), com[frame].copy(), feet[frame].copy()
            best_distance = before
            for attempt in range(self.double_support.max_attempts):
                if best_distance <= tolerance:
                    break
                side = (priority + attempt) % 2
                mask = sides == side
                record = dict(attempt=attempt + 1, side=side, accepted=False, stage="geometry")
                shift, geometry = find_foot_shift(best_com, best_feet[~mask], best_feet[mask], solver_cfg)
                proposed = best_feet[mask, :2].mean(axis=0) + shift
                origin = origins[phase_ids[frame, side]]
                total = proposed - origin
                total *= min(1.0, self.com_hull.max_shift / max(np.linalg.norm(total), 1e-12))
                shift = origin + total - best_feet[mask, :2].mean(axis=0)
                record.update(shift=shift.tolist(), geometry=geometry)
                if np.linalg.norm(shift) <= 1e-7:
                    record["reason"] = "no_improving_geometric_shift"
                    event["attempts"].append(record)
                    continue
                goals = best_feet.copy()
                goals[mask, :2] += shift
                goals[:, 2] = feet[frame, :, 2]  # Never accumulate sole-height error while alternating.
                hard = contacts[frame].copy()
                hard[side] = False
                soft = np.zeros(2, dtype=bool)
                soft[side] = True
                record["stage"] = "ik"
                try:
                    candidate, candidate_com, candidate_feet = self._ds_solve_pose(
                        frame,
                        best_pose,
                        best_pose,
                        goals,
                        hard,
                        soft,
                        reference[frame],
                        contexts,
                        contacts,
                        locked,
                        nominal,
                        original,
                        side,
                    )
                    record.update(
                        stage="post_fk",
                        com=candidate_com.tolist(),
                        actual_centres=[candidate_feet[sides == foot].mean(axis=0).tolist() for foot in (0, 1)],
                    )
                    for foot in (0, 1):
                        actual_shift = candidate_feet[sides == foot, :2].mean(axis=0) - origins[phase_ids[frame, foot]]
                        if np.linalg.norm(actual_shift) > self.com_hull.max_shift + tolerance:
                            raise RuntimeError("actual cumulative foot shift exceeds phase limit")
                    distance = touchdown_distance(candidate_com, candidate_feet)
                    record["actual_distance"] = distance
                    if distance >= best_distance - 1e-7:
                        raise RuntimeError("post-IK CoM/hull distance did not improve")
                    best_pose, best_com, best_feet, best_distance = candidate, candidate_com, candidate_feet, distance
                    record.update(accepted=True, reason="contained" if distance <= tolerance else "improved")
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    record["reason"] = str(exc)
                event["attempts"].append(record)
                LOGGER.info(
                    "COM-HULL-DS frame=%d attempt=%d side=%d accepted=%s distance=%.6f",
                    frame,
                    attempt + 1,
                    side,
                    record["accepted"],
                    best_distance,
                )
            if best_distance < before - 1e-7:
                try:
                    frame_failures, frame_successes = [], []
                    trial, goals_log, end = self._ds_propagate(
                        motion,
                        feet,
                        frame,
                        best_pose,
                        best_feet,
                        reference,
                        contexts,
                        contacts,
                        locked,
                        nominal,
                        original,
                        phases,
                        phase_ids,
                        fallback_motion=nominal_omni,
                        accepted_frames=accepted_frames,
                        failures=frame_failures,
                        successful_frames=frame_successes,
                    )
                    motion = trial
                    com, feet = self._balance_kinematics.trajectory(motion)
                    for k, goal in goals_log.items():
                        metadata["balance_foot_targets"][k] = goal
                    changed[frame_successes] = True
                    accepted_frames[frame_successes] = True
                    fallback_frames[frame_successes] = False
                    for failure in frame_failures:
                        if failure["fallback"] == "original_omni":
                            fallback_frames[failure["frame"]] = True
                    propagation_failures.extend(frame_failures)
                    event.update(
                        accepted=True,
                        final_distance=best_distance,
                        propagation_end=end,
                        propagation_failed_frames=[failure["frame"] for failure in frame_failures],
                        propagation_successful_frames=frame_successes,
                        partial_propagation=bool(frame_failures),
                        reason="contained" if best_distance <= tolerance else "improved_not_contained",
                    )
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    event.update(reason=str(exc), final_distance=before)
            else:
                event.update(reason="no_accepted_current_frame_candidate", final_distance=before)
            events.append(event)
        final_distances = np.full(len(motion), np.nan)
        for frame in np.flatnonzero(contacts.all(axis=1)):
            final_distances[frame] = touchdown_distance(com[frame], feet[frame])
        metadata.update(
            balance_com=com,
            balance_feet_after=feet,
            balance_frame_flow="nominal_omni_then_touchdown_then_alternating_double_support_com_hull",
            balance_com_hull_ds_events=np.asarray([json.dumps(event) for event in events], dtype=str),
            balance_com_hull_ds_triggered_frames=triggered,
            balance_com_hull_ds_changed_frames=changed,
            balance_com_hull_ds_fallback_frames=fallback_frames,
            balance_com_hull_ds_propagation_failures=np.asarray(
                [json.dumps(failure) for failure in propagation_failures], dtype=str
            ),
            balance_com_hull_ds_fallback_policy="per_frame_original_omni_preserve_accepted_frames",
            balance_com_hull_ds_distances=final_distances,
            balance_com_hull_ds_max_attempts=self.double_support.max_attempts,
            balance_com_hull_ds_priority="earliest_liftoff_preserve_next_support",
            balance_com_hull_ds_thigh_weight=self.double_support.thigh_weight,
            balance_com_hull_ds_converged=bool(np.all(final_distances[np.isfinite(final_distances)] <= tolerance)),
        )
        touchdown_distances = np.array(
            [
                touchdown_distance(com[json.loads(event)["touchdown"]], feet[json.loads(event)["touchdown"]])
                for event in metadata.get("balance_com_hull_events", [])
            ]
        )
        metadata["balance_com_hull_touchdown_distances_after_ds"] = touchdown_distances
        metadata["balance_converged"] = (
            bool(metadata["balance_converged"])
            and metadata["balance_com_hull_ds_converged"]
            and bool(np.all(touchdown_distances <= tolerance))
        )
        return motion, metadata

    def _refine_balance(self, motion, contexts, sequences, locked, nominal, original, **kwargs):
        motion, metadata = super()._refine_balance(motion, contexts, sequences, locked, nominal, original, **kwargs)
        return self._refine_double_support(motion, metadata, contexts, sequences, locked, nominal, original)
