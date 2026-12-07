"""Shared SOCP/IPOP foot search with continuous or deferred touchdown IK."""

import logging
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from holosoma_retargeting.src import balance_late_touchdown as late
from holosoma_retargeting.src import balance_leg_chain as leg_chain
from holosoma_retargeting.src import balance_leg_chain10 as leg_chain10
from holosoma_retargeting.src.balance import (
    BalanceSchedule,
    BalanceTarget,
    balance_converged,
    balance_errors,
    foot_side,
    motion_states,
    outside_support,
    project_support,
    sole_polygon,
)
from holosoma_retargeting.src.balance_human_preview import causal_velocity
from holosoma_retargeting.src.balance_source_offsets import (
    graded_source_offsets,
    hold_planted_source_offsets,
    source_anchor_error,
)
from holosoma_retargeting.src.balance_vhip import predict_touchdown


@dataclass
class Candidate:
    shift: np.ndarray
    score: float
    distance: float
    payload: object


def foot_penalty_weight(cfg, previous_edited):
    """Only the XY placement penalty changes; the Omni objective is untouched."""
    return cfg.foot_position_weight * (cfg.foot_weight_after_edit if previous_edited else 1.0)


def xcom_distance(point, polygon, padding):
    """Distance to polygon Minkowski-summed with a disk; no change to the real sole."""
    return max(0.0, outside_support(point, polygon) - padding)


def search_ipop(evaluate, initial, cfg, seed, *, frame=None, rejections=None, on_status=None):
    """At most max_iterations generations TOTAL, including all IPOP restarts.

    Callback returns None for infeasible candidates. The incumbent is never
    replaced by a worse candidate; no feasible candidate means return None.
    """
    import cma  # noqa: PLC0415

    if on_status is not None:
        on_status({"stage": "baseline", "generation": 0})
    best = evaluate(np.asarray(initial, dtype=float).copy())
    if np.linalg.norm(initial) > 1e-12:
        reference = evaluate(np.zeros(2))
        if reference is not None and (best is None or reference.score < best.score):
            best = reference
    if rejections:
        logging.getLogger(__name__).info("IPOP frame=%s baseline rejected: %s", frame, dict(rejections))
    history = []
    population = cfg.ipop_population
    stagnation = 0
    restart = 0

    def strategy(mean):
        return cma.CMAEvolutionStrategy(
            mean,
            cfg.ipop_sigma,
            {
                "popsize": population,
                "seed": seed + restart,
                "verbose": -9,
                "verb_log": 0,
                "verb_disp": 0,
                "bounds": [-cfg.max_step_adjustment, cfg.max_step_adjustment],
            },
        )

    es = strategy(initial)
    for generation in range(cfg.max_iterations):
        samples = es.ask()
        scores = []
        improved = False
        feasible = 0
        for sample_index, sample in enumerate(samples):
            if on_status is not None:
                on_status(
                    {
                        "stage": "candidate",
                        "generation": generation + 1,
                        "candidate": sample_index + 1,
                        "population": population,
                    }
                )
            candidate = evaluate(np.asarray(sample))
            scores.append(1e30 if candidate is None else candidate.score)
            if candidate is not None:
                feasible += 1
                if best is None or candidate.score < best.score:
                    best, improved = candidate, True
        es.tell(samples, scores)
        if on_status is not None:
            on_status(
                {
                    "stage": "generation_done",
                    "generation": generation + 1,
                    "population": population,
                    "feasible": feasible,
                    "distance": None if best is None else best.distance,
                }
            )
        logging.getLogger(__name__).info(
            "IPOP frame=%s generation %d/%d, population=%d, feasible=%d, best_distance=%s, rejected=%s",
            frame,
            generation + 1,
            cfg.max_iterations,
            population,
            feasible,
            None if best is None else best.distance,
            {} if rejections is None else dict(rejections),
        )
        history.append(
            (
                generation,
                population,
                restart,
                feasible,
                np.nan if best is None else best.distance,
                np.nan if best is None else best.score,
            )
        )
        if best is not None and best.payload["converged"]:
            break
        stagnation = 0 if improved else stagnation + 1
        if stagnation >= cfg.ipop_restart_stagnation and generation + 1 < cfg.max_iterations:
            population *= 2
            restart += 1
            stagnation = 0
            es = strategy(initial if best is None else best.shift)
    return best, history


def execute_foot_plan(  # noqa: PLR0917
    r, frame, motion, before, targets, reference, sides, contacts, contexts, locked, nominal, original, tracking_sides
):
    """Realize an already accepted plan at this frame only; no foot search."""
    cfg = r.balance
    offsets = np.array(
        [(targets[frame, sides == side, :2] - reference[frame, sides == side, :2]).mean(axis=0) for side in (0, 1)]
    )
    lap, adj, points = contexts[frame].target(offsets)
    pose, _ = r.iterate(
        q_locked=locked[frame],
        q_n=motion[frame].copy(),
        q_t_last=(motion[frame - 1] if frame else before[0]).copy(),
        target_laplacian=lap,
        adj_list=adj,
        obj_pts_local=points,
        foot_sticking=contacts_to_dict(contacts[frame]),
        w_nominal_tracking=r.w_nominal_tracking_init
        if original
        else r.w_nominal_tracking_init * np.exp(-frame / r.nominal_tracking_tau),
        q_a_nominal=None if nominal is None else nominal[frame, r.q_a_indices],
        n_iter=cfg.ik_iterations,
        frame_idx=frame,
        balance_target=BalanceTarget(
            None, targets[frame], contacts[frame], track_swing=False, track_xy_sides=tracking_sides
        ),
    )
    com, feet = r._balance_kinematics.forward(pose)
    stance = contacts[frame, sides]
    tracking = tracking_sides[sides]
    error = max(
        np.max(np.abs(feet[stance] - targets[frame, stance]), initial=0),
        np.max(np.abs(feet[tracking, :2] - targets[frame, tracking, :2]), initial=0),
    )
    return pose, com, feet, float(error)


def refine_ipop(  # noqa: PLR0917
    r,
    motion,
    contexts,
    contacts,
    locked,
    nominal,
    original,
    *,
    nominal_frame=None,
    on_commit=None,
    human_preview=None,
    nominal_stance_frame=None,
    source_frame=None,
):
    """No persistent activation flag, no failure on exhausted search budget."""
    cfg = r.balance
    dual_leg_mode = cfg.touchdown_ik_timing == "leg_chain_10"
    leg_mode = cfg.touchdown_ik_timing in ("leg_chain_5", "leg_chain_10")
    late_mode = cfg.touchdown_ik_timing in ("pre_touchdown", "leg_chain_5", "leg_chain_10")
    policy = leg_chain10 if dual_leg_mode else leg_chain if leg_mode else late
    method = "SOCP" if cfg.placement_optimizer == "socp" else "IPOP"
    logging.getLogger(__name__).info("%s IK scope: current_frame_only (no past/future IK)", method)
    logging.getLogger(__name__).info(
        "%s timing=%s, search last %d swing frames; deferred correction and stance tracking"
        if late_mode
        else "%s timing=%s, continuous plan execution (window setting=%d)",
        method,
        cfg.touchdown_ik_timing,
        cfg.touchdown_search_window_frames,
    )
    logging.getLogger(__name__).info(
        "%s XCoM/DCM buffer=%.3f m, trigger beyond buffer=%.3f m; ZMP hull unchanged",
        method,
        cfg.xcom_support_padding,
        cfg.xcom_trigger_threshold,
    )
    motion = motion.copy()  # Private provisional poses plus read-only future preview.
    committed = motion.copy()
    first_trial = (
        source_frame(0, motion[0].copy(), np.zeros((len(contexts[0].point_sides), 3)), None)
        if source_frame is not None
        else nominal_frame(0, motion[0].copy())
        if nominal_frame is not None
        else None
    )
    if first_trial is not None:
        if human_preview is not None:
            # Only sole geometry is initialized from the first solved pose.
            # Human XYZ preview, not future FK of these seeds, drives VHIP.
            displacement = motion[:, :3] - motion[0, :3]
            motion[:] = first_trial
            motion[:, :3] += displacement
        else:
            motion[0] = first_trial
    before = motion.copy()
    com, feet = r._balance_kinematics.trajectory(motion)
    preview_com = com.copy()
    sides = np.array([foot_side(name) for name in r.foot_links])
    original_feet = feet.copy()
    reference = r._human_reference_feet(before, feet, contexts, sides)
    if human_preview is not None:
        # Read-only future foot XY follows the known human source, rather than
        # jumping back to an initial frozen robot foot during swing planning.
        original_feet[1:] = reference[1:]
    schedule_feet = reference.copy()
    schedule_feet[0] = feet[0]
    schedule = BalanceSchedule(
        schedule_feet, contacts, sides, cfg, r._balance_kinematics.marker_heights, allow_flight=True
    )
    flight = ~schedule.supported
    resumed = schedule.supported & np.r_[False, flight[:-1]]
    shifts = np.zeros((len(schedule.phases), 2))
    targets = schedule.foot_targets(shifts)
    requested_targets = targets.copy()
    edited = np.zeros(len(motion), dtype=bool)
    triggered = np.zeros(len(motion), dtype=bool)
    feasible_frames = np.zeros(len(motion), dtype=bool)
    distances = np.full(len(motion), np.nan)
    search_window_frames = np.zeros(len(motion), dtype=bool)
    weights = np.full(len(motion), cfg.foot_position_weight)
    generations = np.zeros(len(motion), dtype=int)
    planned_phases = np.zeros(len(schedule.phases), dtype=bool)
    plan_anchors = {}
    fixed_stance_anchors = {}
    fixed_stance_phases = np.zeros(len(schedule.phases), dtype=bool)
    execution_frames = np.zeros(len(motion), dtype=bool)
    execution_failed = np.zeros(len(motion), dtype=bool)
    execution_errors = np.full(len(motion), np.nan)
    soft_foot_errors = np.full((len(motion), 2), np.nan)
    landing_errors = np.full(len(schedule.phases), np.nan)
    landing_accepted = np.zeros(len(schedule.phases), dtype=bool)
    landing_sources = np.full(len(schedule.phases), "none", dtype="U32")
    stance_projection = np.zeros(len(motion), dtype=bool)
    stance_projection_failed = np.zeros(len(motion), dtype=bool)
    fallback_modes = np.full(len(motion), "none", dtype="U32")
    records = []
    failures = []
    rejection_summary = []
    with logging_redirect_tqdm(), tqdm(total=len(motion), desc=f"Retargeting ({method})", unit="frame") as progress:

        def stance_target(frame):
            """Only existing contact anchors; a new landing remains soft in XY."""
            points = feet[frame].copy()
            flags = np.zeros(2, dtype=bool)
            for side in (0, 1):
                active = schedule.phase_ids[frame, side]
                if active < 0:
                    continue
                anchor = plan_anchors.get(active, fixed_stance_anchors.get(active))
                if anchor is not None:
                    points[sides == side] = anchor
                    flags[side] = True
            return BalanceTarget(None, points, flags, track_swing=False) if flags.any() else None

        def anchor_error(points, target):
            if target is None:
                return 0.0
            mask = target.contacts[sides]
            return float(np.max(np.abs(points[mask] - target.feet[mask]), initial=0))

        def project_current_omni(frame, target):
            if nominal_stance_frame is None or target is None:
                return False
            stance_projection[frame] = True
            previous = committed[frame - 1] if frame else before[0]
            try:
                pose = nominal_stance_frame(frame, previous.copy(), target)
                pose_com, pose_feet = r._balance_kinematics.forward(pose)
                if anchor_error(pose_feet, target) > cfg.contact_tolerance * 1.1:
                    raise RuntimeError("Omni stance projection did not meet anchor tolerance")
                motion[frame], com[frame], feet[frame] = pose, pose_com, pose_feet
                return True
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                stance_projection_failed[frame] = True
                progress.write(f"Frame {frame}: anchored Omni failed: {exc}")
                return False

        def retain_current_anchored_pose(frame):
            if not dual_leg_mode:
                return
            target = stance_target(frame)
            if anchor_error(feet[frame], target) <= cfg.contact_tolerance * 1.1:
                fallback_modes[frame] = "current_anchored_omni"
                return
            if project_current_omni(frame, target):
                fallback_modes[frame] = "projected_current_omni"
                return
            # Last resort only: never commit a moving support foot as if valid.
            if frame:
                motion[frame] = committed[frame - 1].copy()
                com[frame], feet[frame] = r._balance_kinematics.forward(motion[frame])
                fallback_modes[frame] = "previous_pose_anchor_failure"
                progress.write(f"Frame {frame}: no current anchor-feasible pose; retaining previous pose")

        def latch_actual_landing(frame, landing_sides, source):
            for side in (0, 1):
                if not landing_sides[side]:
                    continue
                mask = sides == side
                if (
                    np.max(np.abs(feet[frame, mask, 2] - targets[frame, mask, 2]), initial=0)
                    > cfg.contact_tolerance * 1.1
                ):
                    continue
                active = schedule.phase_ids[frame, side]
                landing_errors[active] = float(
                    np.linalg.norm(feet[frame, mask, :2].mean(axis=0) - requested_targets[frame, mask, :2].mean(axis=0))
                )
                plan_anchors[active] = feet[frame, mask].copy()
                targets[frame : schedule.phases[active].end + 1, mask] = plan_anchors[active]
                landing_accepted[active] = True
                landing_sources[active] = source

        def finish_source_frame(frame):
            # No nominal IK followed by correction IK. Source targets are
            # displaced first, then one Omni solve produces the committed pose.
            previous = committed[frame - 1] if frame else motion[0]
            goals = reference[frame].copy()
            hard = np.zeros(2, dtype=bool)
            soft = np.zeros(2, dtype=bool)
            landing = np.zeros(2, dtype=bool)
            swing_side, displacement = -1, np.zeros(2)
            upcoming = late.next_touchdown(schedule, frame)
            if upcoming is not None:
                td, index = upcoming
                side = schedule.phases[index].side
                if planned_phases[index] and td - frame <= 10 and not schedule.contacts[frame, side]:
                    fraction = np.clip((frame - (td - 10) + 1) / 10, 0, 1)
                    swing_side, displacement = side, fraction * shifts[index]
                    goals[sides == side, :2] += displacement
                    soft[side] = True
            for side in (0, 1):
                active = schedule.phase_ids[frame, side]
                if active < 0:
                    continue
                mask = sides == side
                if active in plan_anchors:
                    hard[side] = True
                    goals[mask] = plan_anchors[active]
                elif planned_phases[active]:
                    landing[side] = soft[side] = True
                    goals[mask] = schedule.phases[active].points
                    goals[mask, :2] += shifts[active]
                    swing_side, displacement = side, shifts[active]
            offsets = graded_source_offsets(
                list(r.laplacian_match_links), swing_side, displacement, hard, cfg.leg_stance_shift_ratio
            )
            for side in (0, 1):
                if hard[side]:
                    mask = sides == side
                    held_offset = goals[mask, :2].mean(axis=0) - reference[frame, mask, :2].mean(axis=0)
                    offsets = hold_planted_source_offsets(offsets, list(r.laplacian_match_links), side, held_offset)
            target = (
                BalanceTarget(
                    None,
                    goals,
                    hard,
                    track_swing=False,
                    soft_xy_sides=soft,
                    landing_z_sides=landing,
                    relative_stance=True,
                    fixed_stance_center=True,
                )
                if hard.any() or soft.any()
                else None
            )
            try:
                pose = motion[0].copy() if frame == 0 else source_frame(frame, previous.copy(), offsets, target)
                pose_com, pose_feet = r._balance_kinematics.forward(pose)
                error = source_anchor_error(pose_feet, sides, target) if target is not None else 0.0
                if error > cfg.contact_tolerance * 1.1:
                    raise RuntimeError(f"source-offset Omni stance error={error:.6f} m")
                motion[frame], com[frame], feet[frame] = pose, pose_com, pose_feet
                execution_errors[frame] = error
                execution_frames[frame] = bool(soft.any())
                for side in (0, 1):
                    mask = sides == side
                    if soft[side]:
                        soft_foot_errors[frame, side] = np.max(
                            np.linalg.norm(pose_feet[mask, :2] - goals[mask, :2], axis=1)
                        )
                    active = schedule.phase_ids[frame, side]
                    if active >= 0 and active not in plan_anchors:
                        plan_anchors[active] = pose_feet[mask].copy()
                        landing_accepted[active] = True
                        landing_sources[active] = "single_source_omni"
                        landing_errors[active] = np.linalg.norm(
                            pose_feet[mask, :2].mean(axis=0) - requested_targets[frame, mask, :2].mean(axis=0)
                        )
                    if active >= 0:
                        targets[frame, mask] = goals[mask] if hard[side] else plan_anchors[active]
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                execution_failed[frame] = True
                motion[frame] = previous.copy()
                com[frame], feet[frame] = r._balance_kinematics.forward(previous)
                fallback_modes[frame] = "single_omni_anchor_failure"
                progress.write(f"Frame {frame}: source-offset Omni failed: {exc}")
            committed[frame] = motion[frame]
            if on_commit is not None:
                on_commit(frame, committed[frame].copy())
            progress.update(1)

        def finish_frame(frame):
            if source_frame is not None:
                finish_source_frame(frame)
                return
            # Execute the accepted plan AFTER detection/search, then commit once.
            tracking_sides = (
                policy.execution_sides(schedule, planned_phases, frame)
                if late_mode
                else np.any(schedule.correction_weights[frame] * planned_phases[None, :] > 1e-9, axis=1)
            )
            if dual_leg_mode:
                if tracking_sides.any():
                    tracking_sides |= schedule.contacts[frame]
                # Once support is used in a correction, keep its actual anchor
                # through liftoff. Do not adopt a new Omni-trial foot every frame.
                for side in (0, 1):
                    active = schedule.phase_ids[frame, side]
                    if active < 0:
                        continue
                    mask = sides == side
                    if tracking_sides[side] and not planned_phases[active] and active not in fixed_stance_anchors:
                        previous_contact = frame > 0 and schedule.contacts[frame - 1, side]
                        fixed_stance_anchors[active] = feet[frame - 1 if previous_contact else frame, mask].copy()
                        fixed_stance_phases[active] = True
                    if active in fixed_stance_anchors:
                        targets[frame : schedule.phases[active].end + 1, mask] = fixed_stance_anchors[active]
                        tracking_sides[side] = True
            landing_sides = np.zeros(2, dtype=bool)
            if dual_leg_mode:
                for side in (0, 1):
                    active = schedule.phase_ids[frame, side]
                    landing_sides[side] = active >= 0 and planned_phases[active] and active not in plan_anchors
            if tracking_sides.any():
                execution_frames[frame] = True
                progress.set_postfix_str(f"frame={frame} IK executing accepted foot plan")
                try:
                    if dual_leg_mode:
                        target = stance_target(frame)
                        if anchor_error(feet[frame], target) > cfg.contact_tolerance * 1.1:
                            project_current_omni(frame, target)
                    if leg_mode:
                        pose, pose_com, pose_feet, error = policy.execute(
                            r,
                            frame,
                            motion,
                            targets,
                            sides,
                            schedule,
                            shifts,
                            tracking_sides,
                            **({"landing_sides": landing_sides} if dual_leg_mode else {}),
                        )
                    else:
                        pose, pose_com, pose_feet, error = execute_foot_plan(
                            r,
                            frame,
                            motion,
                            before,
                            targets,
                            reference,
                            sides,
                            schedule.contacts,
                            contexts,
                            locked,
                            nominal,
                            original,
                            tracking_sides,
                        )
                    execution_errors[frame] = error
                    actual_speed = 0.0
                    if late_mode and frame:
                        tracked = tracking_sides[sides]
                        actual_speed = float(
                            np.max(
                                np.linalg.norm(pose_feet[tracked] - feet[frame - 1, tracked], axis=1) * cfg.fps,
                                initial=0,
                            )
                        )
                    if error <= cfg.contact_tolerance * 1.1 and actual_speed <= cfg.max_swing_speed + 1e-3:
                        motion[frame], com[frame], feet[frame] = pose, pose_com, pose_feet
                        if dual_leg_mode:
                            for side in (0, 1):
                                mask = sides == side
                                if tracking_sides[side] and (not schedule.contacts[frame, side] or landing_sides[side]):
                                    soft_foot_errors[frame, side] = float(
                                        np.max(
                                            np.linalg.norm(pose_feet[mask, :2] - targets[frame, mask, :2], axis=1),
                                            initial=0,
                                        )
                                    )
                            latch_actual_landing(frame, landing_sides, "leg_ik")
                            residual = float(np.nanmax(soft_foot_errors[frame], initial=0))
                            if residual > cfg.contact_tolerance:
                                progress.write(
                                    f"Frame {frame}: accepted closest feasible foot; soft XY residual={residual:.6f} m"
                                )
                    else:
                        execution_failed[frame] = True
                        retain_current_anchored_pose(frame)
                        progress.write(
                            f"Frame {frame}: planned-foot IK residual={error:.6f} m, "
                            f"speed={actual_speed:.6f} m/s; fallback={fallback_modes[frame]}."
                        )
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    execution_failed[frame] = True
                    retain_current_anchored_pose(frame)
                    progress.write(f"Frame {frame}: planned-foot IK failed: {exc}; fallback={fallback_modes[frame]}")

            if dual_leg_mode and execution_failed[frame]:
                if anchor_error(feet[frame], stance_target(frame)) <= cfg.contact_tolerance * 1.1:
                    # A valid ordinary Omni landing is still physical contact;
                    # latch its actual XY instead of dragging a planted foot
                    # toward the unachieved planned target on later frames.
                    latch_actual_landing(frame, landing_sides, "omni_fallback")
            committed[frame] = motion[frame]
            if on_commit is not None:
                on_commit(frame, committed[frame].copy())
            progress.update(1)

        for frame in range(len(motion)):
            if flight[frame]:
                # No support polygon, foot offset or balance IK in flight.
                previous = committed[frame - 1] if frame else motion[0]
                before[frame] = previous.copy() if source_frame is not None else before[frame]
                if frame == 0 and first_trial is not None:
                    pose = first_trial.copy()
                elif source_frame is not None:
                    pose = source_frame(frame, previous.copy(), np.zeros((len(contexts[frame].point_sides), 3)), None)
                elif nominal_frame is not None:
                    pose = nominal_frame(frame, previous.copy())
                else:
                    pose = before[frame].copy()  # Saved ordinary Omni result.
                motion[frame] = committed[frame] = pose
                com[frame], feet[frame] = r._balance_kinematics.forward(pose)
                targets[frame] = feet[frame]
                fallback_modes[frame] = "flight_omni"
                progress.set_postfix_str(f"frame={frame} FLIGHT: original Omni, balance skipped")
                if on_commit is not None:
                    on_commit(frame, pose.copy())
                progress.update(1)
                continue
            if source_frame is not None:
                previous = committed[frame - 1] if frame else motion[0]
                motion[frame] = previous.copy()
                before[frame] = previous.copy()
                com[frame], feet[frame] = r._balance_kinematics.forward(previous)
            elif nominal_frame is not None:
                previous = committed[frame - 1] if frame else before[0]
                progress.set_postfix_str(f"frame={frame} OMNI provisional (not committed)")
                if frame == 0:
                    trial = first_trial
                elif dual_leg_mode and nominal_stance_frame is not None and stance_target(frame) is not None:
                    if project_current_omni(frame, stance_target(frame)):
                        trial = motion[frame].copy()
                    else:
                        trial = nominal_frame(frame, previous.copy())
                else:
                    trial = nominal_frame(frame, previous.copy())
                motion[frame] = trial
                before[frame] = trial
                com[frame], feet[frame] = r._balance_kinematics.forward(trial)
                original_feet[frame] = feet[frame]
            # Existing stance is fixed input. Only a touchdown accepted BEFORE
            # contact owns a new anchor; unplanned feet keep their actual pose.
            for side in (0, 1):
                phase_id = schedule.phase_ids[frame, side]
                if phase_id < 0:
                    continue
                mask = sides == side
                stop = schedule.phases[phase_id].end + 1
                if source_frame is not None and phase_id in plan_anchors:
                    targets[frame:stop, mask] = plan_anchors[phase_id]
                elif planned_phases[phase_id]:
                    if phase_id not in plan_anchors and not dual_leg_mode:
                        plan_anchors[phase_id] = targets[frame, mask].copy()
                    if phase_id in plan_anchors:
                        targets[frame:stop, mask] = plan_anchors[phase_id]
                    # In soft-foot mode a newly landing foot is not anchored to
                    # an unachieved request. finish_frame latches accepted FK.
                elif dual_leg_mode and phase_id in fixed_stance_anchors:
                    targets[frame:stop, mask] = fixed_stance_anchors[phase_id]
                else:
                    targets[frame:stop, mask] = feet[frame, mask]
            if resumed[frame]:
                # Establish the actual new touchdown before using a supported
                # measured state again. No anchor is carried across the gap.
                progress.set_postfix_str(f"frame={frame} CONTACT: resume balance, latch new touchdown")
                finish_frame(frame)
                continue
            tracking_sides = (
                policy.execution_sides(schedule, planned_phases, frame)
                if late_mode
                else np.any(schedule.correction_weights[frame] * planned_phases[None, :] > 1e-9, axis=1)
            )
            upcoming = policy.search_window(schedule, frame, cfg.touchdown_search_window_frames) if late_mode else None
            if late_mode and upcoming is None:
                progress.set_postfix_str(f"frame={frame} OMNI (outside pre-touchdown search window)")
                finish_frame(frame)
                continue
            search_window_frames[frame] = True
            prediction_frame = max(0, frame - 1) if source_frame is not None else frame
            if human_preview is not None or source_frame is not None:
                velocity = causal_velocity(com, prediction_frame, 1 / cfg.fps)
                height = com[prediction_frame, 2] - cfg.ground_height
                if height <= 0:
                    raise ValueError(f"Frame {frame}: robot CoM must be above ground")
                current_xcom = com[prediction_frame, :2] + velocity[:2] / np.sqrt(9.81 / height)
            else:
                _, xi, _ = motion_states(com, 1 / cfg.fps, com[:, 2] - cfg.ground_height)
                current_xcom = xi[frame]
            distances[frame] = xcom_distance(
                current_xcom,
                schedule.actual_support(frame, feet[frame]),
                cfg.xcom_support_padding,
            )
            weights[frame] = foot_penalty_weight(cfg, frame > 0 and edited[frame - 1])
            if distances[frame] <= cfg.xcom_trigger_threshold:
                progress.set_postfix_str(f"frame={frame} TRACKING XCoM={distances[frame]:.4f}m")
                finish_frame(frame)
                continue
            triggered[frame] = True
            future = [(p.start, j) for j, p in enumerate(schedule.phases) if p.start > frame]
            if not future:
                failures.append(frame)
                progress.write(f"Frame {frame}: no future touchdown; keeping current plan.")
                progress.set_postfix_str(f"frame={frame} KEEP (no future touchdown)")
                finish_frame(frame)
                continue
            touchdown, phase_index = upcoming if late_mode else min(future)
            if flight[prediction_frame : touchdown + 1].any():
                # The existing VHIP predictor assumes continuous support.
                # Keep its equations; do not propagate it through flight.
                triggered[frame] = False
                progress.set_postfix_str(f"frame={frame} OMNI: flight interrupts supported preview")
                finish_frame(frame)
                continue
            phase = schedule.phases[phase_index]
            markers = sides == phase.side
            center = phase.points[:, :2].mean(axis=0)
            anchor_feet = feet[frame].copy()
            current_stance = schedule.contacts[frame, sides]
            anchor_feet[current_stance] = targets[frame, current_stance]
            zero, coefficient = (
                policy.candidate_template(schedule, frame, phase_index, targets, original_feet, anchor_feet)
                if late_mode
                else schedule.candidate_template(frame, phase_index, shifts, targets, anchor_feet)
            )
            if late_mode and frame:
                zero[frame - 1, markers] = feet[frame - 1, markers]
            evaluation_failures = 0
            rejected = Counter()
            rejection_details = {}

            def reject(reason, detail="", *, counts=rejected, details=rejection_details):
                counts[reason] += 1
                if reason not in details:
                    details[reason] = detail

            logging.getLogger(__name__).info(
                "%s frame=%d touchdown=%d, current_xcom_distance=%.6f m",
                method,
                frame,
                touchdown,
                distances[frame],
            )

            status = {"stage": "start", "generation": 0, "population": 1 if method == "SOCP" else cfg.ipop_population}

            def report_status(event, *, frame=frame, touchdown=touchdown, status=status):
                status.update(event)
                distance = status.get("distance")
                best_text = "none" if distance is None else f"{distance:.5f}m"
                progress.set_postfix_str(
                    f"PAUSED frame={frame} FIX footXY->td={touchdown} {status['stage']} "
                    f"{'iter' if method == 'SOCP' else 'gen'}={status['generation']}/{cfg.max_iterations} "
                    f"candidate={status.get('candidate', 0)}/{status['population']} "
                    f"feasible={status.get('feasible', 0)} best={best_text}"
                )

            report_status({})

            tracked_sides = tracking_sides.copy()

            def evaluate(
                shift,
                *,
                center=center,
                com=com,
                touchdown=touchdown,
                zero=zero,
                markers=markers,
                coefficient=coefficient,
                frame=frame,
                motion=motion,
                feet=feet,
                phase_index=phase_index,
                reject=reject,
                report_status=report_status,
                tracking_sides=tracked_sides,
                prediction_frame=prediction_frame,
            ):
                nonlocal evaluation_failures
                if np.linalg.norm(shift) > cfg.max_step_adjustment + 1e-9:
                    return reject("shift_limit")
                if np.linalg.norm(center + shift - com[touchdown, :2]) > cfg.max_leg_reach_xy:
                    return reject("reach_before_ik")
                candidate_targets = zero.copy()
                candidate_targets[:, markers, :2] += coefficient[:, None, None] * shift[None, None, :]
                speed = (
                    np.linalg.norm(
                        np.diff(
                            candidate_targets[max(0, frame - 1) if late_mode else frame : touchdown + 1, markers],
                            axis=0,
                        ),
                        axis=2,
                    )
                    * cfg.fps
                )
                if np.max(speed, initial=0) > cfg.max_swing_speed + 1e-6:
                    return reject("swing_before_ik", f"peak={np.max(speed):.6f} m/s, limit={cfg.max_swing_speed}")
                candidate_motion = motion.copy()
                stage = "source_mesh"
                try:
                    if not late_mode:
                        stage = "source_mesh"
                        offsets = np.array(
                            [
                                (
                                    candidate_targets[frame, sides == side, :2] - reference[frame, sides == side, :2]
                                ).mean(axis=0)
                                for side in (0, 1)
                            ]
                        )
                        lap, adj, points = contexts[frame].target(offsets)
                        stance = schedule.contacts[frame, sides]
                        seed = motion[frame]
                        if (
                            frame
                            and np.max(np.abs(feet[frame, stance] - candidate_targets[frame, stance]), initial=0)
                            > cfg.contact_tolerance
                        ):
                            seed = candidate_motion[frame - 1]
                        stage = "ik"
                        report_status({"stage": f"IK frame={frame} (max {cfg.ik_iterations} iterations)"})
                        current_pose, _ = r.iterate(
                            q_locked=locked[frame],
                            q_n=seed.copy(),
                            q_t_last=(candidate_motion[frame - 1] if frame else before[0]).copy(),
                            target_laplacian=lap,
                            adj_list=adj,
                            obj_pts_local=points,
                            foot_sticking=contacts_to_dict(schedule.contacts[frame]),
                            w_nominal_tracking=r.w_nominal_tracking_init
                            if original
                            else r.w_nominal_tracking_init * np.exp(-frame / r.nominal_tracking_tau),
                            q_a_nominal=None if nominal is None else nominal[frame, r.q_a_indices],
                            n_iter=cfg.ik_iterations,
                            frame_idx=frame,
                            balance_target=BalanceTarget(
                                None,
                                candidate_targets[frame],
                                schedule.contacts[frame],
                                track_swing=False,
                                track_xy_sides=tracking_sides,
                            ),
                        )
                        # Commit exactly one pose. Adjacent poses are read-only
                        # inputs for initialization/derivatives, never IK outputs.
                        candidate_motion[frame] = current_pose
                        # Joint/collision constraints are enforced inside Omni IK.
                        # Do not impose a second candidate-level geometry rejection.
                    stage = "vhip"
                    report_status({"stage": "VHIP"})
                    candidate_com, candidate_feet = (
                        (com.copy(), feet.copy()) if late_mode else r._balance_kinematics.trajectory(candidate_motion)
                    )
                    if human_preview is not None:
                        lookahead, velocity, current, terminal = human_preview.trajectory(
                            candidate_com, prediction_frame, touchdown
                        )
                        predicted = predict_touchdown(
                            lookahead, velocity, current, terminal, 1 / cfg.fps, cfg.ground_height
                        )
                    else:
                        prediction_com = candidate_com.copy()
                        if source_frame is not None:
                            prediction_com[frame:] = preview_com[frame:]
                        velocity, _, _ = motion_states(
                            prediction_com, 1 / cfg.fps, prediction_com[:, 2] - cfg.ground_height
                        )
                        if source_frame is not None:
                            velocity[prediction_frame] = causal_velocity(candidate_com, prediction_frame, 1 / cfg.fps)
                        predicted = predict_touchdown(
                            prediction_com, velocity, prediction_frame, touchdown, 1 / cfg.fps, cfg.ground_height
                        )
                    # Future poses have NOT been solved by IK. Score the prediction
                    # against the planned sole, not stale future FK positions.
                    polygon = sole_polygon(candidate_targets[touchdown, markers], cfg.support_margin)
                    raw_residual = predicted - project_support(predicted, polygon)
                    raw_distance = float(np.linalg.norm(raw_residual))
                    distance = max(0.0, raw_distance - cfg.xcom_support_padding)
                    residual = raw_residual * (distance / raw_distance) if raw_distance > 1e-12 else np.zeros(2)
                    if human_preview is not None:
                        begin = prediction_frame - current
                        stop = begin + len(lookahead)
                        local_schedule = SimpleNamespace(
                            contacts=schedule.contacts[begin:stop],
                            sides=schedule.sides,
                            actual_support=lambda k, points: schedule.actual_support(begin + k, points),
                        )
                        errors = balance_errors(
                            lookahead,
                            candidate_feet[begin:stop],
                            candidate_targets[begin:stop],
                            local_schedule,
                            cfg,
                            current,
                            current,
                        )
                    else:
                        errors = balance_errors(
                            candidate_com,
                            candidate_feet,
                            candidate_targets,
                            schedule,
                            cfg,
                            frame,
                            frame,
                        )
                    tracked = tracking_sides[sides]
                    plan_error = np.max(
                        np.abs(candidate_feet[frame, tracked, :2] - candidate_targets[frame, tracked, :2]), initial=0
                    )
                    if not late_mode and plan_error > cfg.contact_tolerance * 1.1:
                        return reject("planned_foot_after_ik", f"error={plan_error:.6f} m")
                    if not late_mode and errors["contact_error"] > cfg.contact_tolerance * 1.1:
                        return reject("contact_after_ik", f"error={errors['contact_error']:.6f} m")
                    if not late_mode and errors["swing_speed_violation"] > 1e-3:
                        return reject("swing_after_ik", f"excess={errors['swing_speed_violation']:.6f} m/s")
                    if (
                        np.linalg.norm(
                            candidate_targets[touchdown, markers, :2].mean(axis=0) - candidate_com[touchdown, :2]
                        )
                        > cfg.max_leg_reach_xy
                    ):
                        return reject("reach_after_ik")
                    if frame and not late_mode:
                        swinging = ~(schedule.contacts[frame, sides] & schedule.contacts[frame - 1, sides])
                        step_speed = (
                            np.linalg.norm(
                                candidate_feet[frame, swinging] - feet[frame - 1, swinging],
                                axis=1,
                            )
                            * cfg.fps
                        )
                        if np.max(step_speed, initial=0) > cfg.max_swing_speed + 1e-3:
                            return reject("swing_after_ik", "current-frame transition exceeds speed limit")
                    errors["capture_error"] = distance
                    score = cfg.balance_distance_weight * distance**2 + weights[frame] * float(shift @ shift)
                    return Candidate(
                        shift.copy(),
                        score,
                        distance,
                        {
                            "motion": candidate_motion,
                            "com": candidate_com,
                            "feet": candidate_feet,
                            "targets": candidate_targets,
                            "converged": balance_converged(errors, cfg),
                            "residual": residual,
                        },
                    )
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    evaluation_failures += 1
                    return reject(stage + "_error", f"frame={frame}: {exc}")

            if cfg.placement_optimizer == "socp":
                from holosoma_retargeting.src.balance_socp import search_socp  # noqa: PLC0415

                def constraints_for(
                    position,
                    *,
                    center=center,
                    com=com,
                    touchdown=touchdown,
                    zero=zero,
                    coefficient=coefficient,
                    markers=markers,
                    frame=frame,
                ):
                    constraints = [
                        cp.norm(position, 2) <= cfg.max_step_adjustment,
                        cp.norm(center + position - com[touchdown, :2], 2) <= cfg.max_leg_reach_xy,
                    ]
                    for k in range(max(1, frame) if late_mode else frame + 1, touchdown + 1):
                        changes = zero[k, markers] - zero[k - 1, markers]
                        blend = coefficient[k] - coefficient[k - 1]
                        constraints.extend(
                            cp.norm(cp.hstack([step[:2] + blend * position, step[2]]), 2)
                            <= cfg.max_swing_speed / cfg.fps
                            for step in changes
                        )
                    return constraints

                best, history = search_socp(
                    evaluate,
                    shifts[phase_index],
                    cfg,
                    frame=frame,
                    rejections=rejected,
                    on_status=report_status,
                    constraints_for=constraints_for,
                    foot_weight=weights[frame],
                )
            else:
                best, history = search_ipop(
                    evaluate,
                    shifts[phase_index],
                    cfg,
                    cfg.ipop_seed + frame,
                    frame=frame,
                    rejections=rejected,
                    on_status=report_status,
                )
            rejection_summary.append((frame, repr(dict(rejected)), repr(rejection_details)))
            logging.getLogger(__name__).info(
                "%s frame=%d rejection details (first example per reason): %s",
                method,
                frame,
                rejection_details,
            )
            generations[frame] = len(history)
            records.extend((frame, *row, weights[frame], evaluation_failures) for row in history)
            if best is None:
                failures.append(frame)
                progress.write(f"Frame {frame}: no feasible candidate; keeping prior plan and continuing.")
                progress.set_postfix_str(f"frame={frame} KEEP (no feasible candidate)")
                finish_frame(frame)
                continue
            feasible_frames[frame] = True
            edited[frame] = np.linalg.norm(best.shift - shifts[phase_index]) > 1e-7
            planned_phases[phase_index] |= edited[frame]
            shifts[phase_index] = best.shift
            motion, com, feet, targets = (best.payload[key] for key in ("motion", "com", "feet", "targets"))
            requested_targets[frame:] = targets[frame:]
            if not best.payload["converged"]:
                failures.append(frame)
            progress.write(
                f"{method} frame {frame}: generations={len(history)}, distance={best.distance:.6f} m, "
                f"foot_weight={weights[frame]:.3g}, feasible=True"
            )
            progress.set_postfix_str(f"frame={frame} RESUME best={best.distance:.5f}m")
            finish_frame(frame)
    try:
        _, xi, zmp = motion_states(
            com, 1 / cfg.fps, com[:, 2] - cfg.ground_height, model="vhip", support_mask=schedule.supported
        )
        stance_check = {"fixed_stance_center": True} if source_frame is not None else {}
        final_errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(motion) - 1, **stance_check)
        for index, _phase in enumerate(schedule.phases):
            if np.linalg.norm(shifts[index]) > 1e-7:
                errors = balance_errors(
                    com, feet, targets, schedule, cfg, 0, len(motion) - 1, phase_index=index, **stance_check
                )
                final_errors["capture_error"] = max(
                    final_errors["capture_error"],
                    0.0,
                    errors["capture_error"] - cfg.xcom_support_padding,
                )
        converged = (
            balance_converged(final_errors, cfg)
            and schedule.supported.any()
            and not np.any(triggered & ~feasible_frames)
            and not execution_failed.any()
        )
    except ValueError:
        xi = np.full((len(motion), 2), np.nan)
        zmp = np.full((len(motion), 2), np.nan)
        converged = False  # Invalid VHIP diagnostics are never replaced with LIPM values.
        final_errors = {"invalid_vhip": np.nan}
    return committed, {
        "qpos_before_balance": before,
        "qpos_before_balance_kind": "pre_ik_seed" if source_frame is not None else "omni_trial",
        "balance_converged": converged,
        "balance_final_error_names": np.array(list(final_errors)),
        "balance_final_errors": np.array(list(final_errors.values())),
        "balance_constraint_owner": "omni_ik",
        "balance_ik_scope": "current_frame_only",
        "balance_frame_flow": "source_plan_add_offsets_single_omni_commit"
        if source_frame is not None
        else f"source_omni_trial_gate_{cfg.placement_optimizer}_foot_ik_commit"
        if nominal_frame is not None
        else "saved_nominal_gate_search_foot_ik_commit",
        "balance_xcom_support_padding": cfg.xcom_support_padding,
        "balance_support_margin": cfg.support_margin,
        "balance_ground_height": cfg.ground_height,
        "balance_stance_mode": "fixed_landing_center_free_yaw" if source_frame is not None else "absolute_xyz",
        "balance_stance_xy_tolerance": getattr(r, "foot_sticking_tolerance", cfg.contact_tolerance),
        "balance_xcom_trigger_threshold": cfg.xcom_trigger_threshold,
        "balance_planning_mode": "socp_future_foot" if method == "SOCP" else "ipop_future_foot",
        "balance_optimizer": cfg.placement_optimizer,
        "balance_touchdown_predictor": "vhip",
        "balance_com": com,
        "balance_velocity_source": "causal_robot_history" if human_preview is not None else "smoothed_clip",
        "balance_human_preview_proxy": human_preview.proxy if human_preview is not None else np.empty((0, 3)),
        "balance_human_preview_weights": human_preview.weights if human_preview is not None else np.empty(0),
        "balance_xcom": xi,
        "balance_zmp": zmp,
        "balance_contacts": schedule.contacts,
        "balance_flight_frames": flight,
        "balance_resume_frames": resumed,
        "balance_diagnostic_valid_frames": schedule.supported & np.isfinite(zmp).all(axis=1),
        "balance_flight_policy": "original_omni_no_balance",
        "balance_foot_targets": requested_targets if dual_leg_mode else targets,
        "balance_execution_foot_targets": targets,
        "balance_soft_foot_error_xy": soft_foot_errors,
        "balance_landing_error_xy": landing_errors,
        "balance_landing_accepted": landing_accepted,
        "balance_landing_source": landing_sources,
        "balance_stance_projection_frames": stance_projection,
        "balance_stance_projection_failed": stance_projection_failed,
        "balance_motion_fallback": fallback_modes,
        "balance_swing_target_constraint": "soft_xy" if dual_leg_mode else "legacy",
        "balance_plan_execution_error_scope": "hard_stance_xyz_and_landing_z" if dual_leg_mode else "legacy",
        "balance_feet_before": reference if source_frame is not None else original_feet,
        "balance_feet_after": feet,
        "balance_foot_links": np.asarray(r.foot_links),
        "balance_foot_sides": sides,
        "balance_human_reference_feet": reference,
        "balance_contact_phases": np.asarray([(p.side, p.start, p.end) for p in schedule.phases], dtype=int).reshape(
            -1, 3
        ),
        "balance_phase_shifts": shifts,
        "balance_correction_dofs": "omni_original_dofs"
        if source_frame is not None
        else "both_leg_chains_only"
        if dual_leg_mode
        else "leg_chain_only"
        if leg_mode
        else "whole_robot",
        "balance_stance_point_shift_ratio": cfg.leg_stance_shift_ratio if dual_leg_mode else 0.0,
        "balance_stance_point_weight": cfg.leg_stance_point_weight if dual_leg_mode else 1.0,
        "balance_leg_ik_solver": "single_omni_source_offsets"
        if source_frame is not None
        else "coupled_two_legs"
        if dual_leg_mode
        else "legacy",
        "balance_fixed_stance_phases": fixed_stance_phases,
        "balance_ik_lead_frames": 10 if dual_leg_mode else 5 if leg_mode else 1 if late_mode else 0,
        "balance_foot_policy": "graded_swing_and_soft_stance_ik_from_touchdown_minus_ten"
        if dual_leg_mode
        else "graded_leg_only_ik_from_touchdown_minus_five"
        if leg_mode
        else "search_last_swing_frames_ik_at_touchdown_minus_one"
        if late_mode
        else "next_touchdown_only_execute_plan_per_frame",
        "balance_touchdown_ik_timing": cfg.touchdown_ik_timing,
        "balance_search_window_size": cfg.touchdown_search_window_frames,
        "balance_search_window_frames": search_window_frames,
        "balance_candidate_validation": "geometry_and_vhip_no_ik" if late_mode else "current_frame_ik_and_vhip",
        "balance_planned_phases": planned_phases,
        "balance_plan_execution_frames": execution_frames,
        "balance_plan_execution_failed": execution_failed,
        "balance_plan_execution_errors": execution_errors,
        "balance_edited_frames": edited,
        "balance_triggered_frames": triggered,
        "balance_trigger_distances": distances,
        "balance_feasible_frames": feasible_frames,
        "balance_foot_weights": weights,
        "balance_frame_iterations": generations,
        "balance_failed_frames": np.array(failures, dtype=int),
        "balance_ipop_rejection_details": np.asarray(rejection_summary, dtype=str).reshape(-1, 3),
        "balance_iterations": int(generations.max()),
        "balance_total_iterations": int(generations.sum()),
        "balance_search_history": np.asarray(records, dtype=float).reshape(-1, 9),
        "balance_ipop_history": np.asarray(records, dtype=float).reshape(-1, 9),
        "balance_ipop_columns": np.array(
            [
                "frame",
                "generation",
                "population",
                "restart",
                "feasible",
                "distance",
                "objective",
                "foot_weight",
                "evaluation_failures",
            ]
        ),
    }


def contacts_to_dict(contacts):
    return {"L_Toe": bool(contacts[0]), "R_Toe": bool(contacts[1])}
