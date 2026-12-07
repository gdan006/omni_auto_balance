"""Joint current-frame Omni IK and future-foot increment in one sequential SOCP.

No future/past IK. Human lookahead is read-only. The old separate solver remains
available through robot_retarget_socp_leg10.py; this module is opt-in via a new runner.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from holosoma_retargeting.src.balance import (
    BalanceSchedule,
    BalanceTarget,
    balance_converged,
    balance_errors,
    contact_mask,
    foot_side,
    motion_states,
    outside_support,
    project_support,
    sole_polygon,
)
from holosoma_retargeting.src.balance_human_preview import causal_velocity
from holosoma_retargeting.src.balance_late_touchdown import next_touchdown
from holosoma_retargeting.src.balance_leg_chain10 import candidate_template
from holosoma_retargeting.src.balance_source_offsets import graded_source_offsets, hold_planted_source_offsets
from holosoma_retargeting.src.balance_vhip import predict_touchdown
from holosoma_retargeting.src.interaction_mesh_retargeter import (
    InteractionMeshRetargeter,
    calculate_laplacian_coordinates,
)


@dataclass
class JointStep:
    """Affine models sharing the SAME dq and ds variables in the Omni SOCP."""

    source_jacobian: np.ndarray
    foot_jacobians: np.ndarray
    residual: np.ndarray
    residual_q: np.ndarray
    residual_s: np.ndarray
    shift: np.ndarray
    radius: float
    cfg: object
    foot_weight: float
    landing_center: np.ndarray
    forecast_com: np.ndarray
    forecast_com_q: np.ndarray
    swing_differences: list
    solution: np.ndarray | None = None
    q_radius: float | None = None

    def formulate(self, dq, ds):
        shift = self.shift + ds
        costs = [
            self.cfg.balance_distance_weight
            * cp.sum_squares(self.residual + self.residual_q @ dq + self.residual_s @ ds),
            self.foot_weight * cp.sum_squares(shift),
        ]
        constraints = [
            cp.norm(ds) <= self.radius,
            cp.norm(shift) <= self.cfg.max_step_adjustment,
            cp.norm(self.landing_center + shift - self.forecast_com[:2] - self.forecast_com_q[:2] @ dq)
            <= self.cfg.max_leg_reach_xy,
        ]
        if self.q_radius is not None:
            constraints.append(cp.norm(dq) <= self.q_radius)
        for difference, coefficient in self.swing_differences:
            constraints.append(
                cp.norm(cp.hstack([difference[:2] + coefficient * shift, difference[2]]))
                <= self.cfg.max_swing_speed / self.cfg.fps
            )
        return costs, constraints


def state_forecast(preview, history, frame, touchdown, position, velocity, *, ground_height=0.0):  # noqa: PLR0917
    """VHIP using the candidate's real current state; no future robot poses solved."""
    end = min(len(history) - 1, touchdown + 2)
    start = max(0, min(frame - 2, end - 4))
    trajectory = history[start : end + 1].copy()
    current = frame - start
    trajectory[current] = position
    future = np.arange(frame + 1, end + 1)
    trajectory[current + 1 :] = preview.forecast(frame, position, velocity, (future - frame) * preview.dt)
    velocities = np.zeros_like(trajectory)
    velocities[current] = velocity
    predicted = predict_touchdown(trajectory, velocities, current, touchdown - start, preview.dt, ground_height)
    return predicted, trajectory[touchdown - start].copy()


def capture_residual(predicted, polygon, padding):
    vector = predicted - project_support(predicted, polygon)
    raw = np.linalg.norm(vector)
    distance = max(0.0, raw - padding)
    return vector * (distance / raw) if raw > 1e-12 else np.zeros(2)


def coupled_capture_model(  # noqa: PLR0917
    preview, history, frame, touchdown, position, velocity, com_jacobian, phase_points, shift, cfg
):
    """Differentiate prediction in c/v, then chain through the actual CoM Jacobian."""

    def residual(c, v, s):
        prediction, terminal_com = state_forecast(
            preview, history, frame, touchdown, c, v, ground_height=cfg.ground_height
        )
        points = phase_points.copy()
        points[:, :2] += s
        polygon = sole_polygon(points, cfg.support_margin)
        return capture_residual(prediction, polygon, cfg.xcom_support_padding), terminal_com

    value, terminal = residual(position, velocity, shift)
    # Past CoM samples are fixed: the causal current velocity changes with c.
    # Differentiate along that dependency, avoiding tiny independent v probes
    # whose signal can be smaller than the ODE integration tolerance.
    rate = 0.0 if frame == 0 else (1.0 if frame == 1 else 1.5) / preview.dt
    state_jac = np.zeros((2, 3))
    for axis in range(3):
        dc = np.eye(3)[axis] * cfg.socp_fd_step
        plus, _ = residual(position + dc, velocity + rate * dc, shift)
        minus, _ = residual(position - dc, velocity - rate * dc, shift)
        state_jac[:, axis] = (plus - minus) / (2 * cfg.socp_fd_step)
    shift_jac = np.zeros((2, 2))
    for axis in range(2):
        increment = np.eye(2)[axis] * cfg.socp_fd_step
        plus, _ = residual(position, velocity, shift + increment)
        minus, _ = residual(position, velocity, shift - increment)
        shift_jac[:, axis] = (plus - minus) / (2 * cfg.socp_fd_step)
    q_jac = state_jac @ com_jacobian
    tau = (touchdown - frame) * preview.dt
    forecast_jac = (1 + tau * np.exp(-tau / preview.velocity_time) * rate) * com_jacobian
    return value, q_jac, shift_jac, terminal, forecast_jac


def _quadratic(weight, vector):
    weight = np.asarray(weight)
    return (
        float(weight * np.sum(vector**2))
        if weight.ndim == 0
        else float(np.sum(weight * vector**2) if weight.ndim == 1 else vector @ weight @ vector)
    )


def _hard_error(r, pose, target, previous_feet, previous_contacts, frame):  # noqa: PLR0917
    """Nonlinear validation; planned XY remains soft, planted centre stays fixed."""
    _, feet = r._balance_kinematics.forward(pose)
    sides = np.array([foot_side(name) for name in r.foot_links])
    excess = 0.0
    if target is not None:
        for side in (0, 1):
            mask = sides == side
            if target.contacts[side]:
                error = max(
                    np.max(abs(feet[mask].mean(axis=0) - target.feet[mask].mean(axis=0))),
                    np.max(abs(feet[mask, 2] - target.feet[mask, 2])),
                )
                excess = max(excess, error - r.balance.contact_tolerance * 1.1)
                if r.activate_foot_sticking:
                    excess = max(
                        excess, np.max(abs(feet[mask, :2] - previous_feet[mask, :2])) - r.foot_sticking_tolerance * 1.1
                    )
            if target.landing_z_sides[side]:
                excess = max(
                    excess, np.max(abs(feet[mask, 2] - target.feet[mask, 2])) - r.balance.contact_tolerance * 1.1
                )
    if r.activate_joint_limits:
        qa = pose[r.q_a_indices]
        excess = max(excess, np.max(r.q_a_lb - qa) - 1e-6, np.max(qa - r.q_a_ub) - 1e-6)
    _, phis = r._update_jacobians_and_phis_from_q(pose)
    excess = max(excess, max((-float(phi) - r.penetration_tolerance - 1e-5 for phi in phis.values()), default=0.0))
    _, phis = r._compute_self_collision_constraints(frame)
    excess = max(excess, max((r._self_collision_tolerance - float(phi) - 1e-5 for phi in phis.values()), default=0.0))
    return max(0.0, float(excess))


def solve_frame(  # noqa: PLR0917
    r,
    seed,
    previous,
    locked,
    context,
    frame,
    target_for,
    offsets_for,
    history,
    preview,
    phase,
    initial_shift,
    nominal,
    original,
    *,
    swing_differences=(),
    previous_edited=False,
):
    """One sequence of <=10 joint SQP/SOCP iterations, then one frame commit."""
    if phase is None:
        raise ValueError("Joint foot search requires an activated gate and a future touchdown phase")
    cfg = r.balance
    shift = initial_shift.copy()
    pose = seed.copy()
    _, adjacency, objects = context.target_point_offsets(offsets_for(shift))
    previous_feet = r._balance_kinematics.forward(previous)[1]
    foot_weight = cfg.foot_position_weight * (cfg.foot_weight_after_edit if previous_edited else 1.0)
    radius = cfg.socp_step_size
    rejected = 0
    active = phase is not None
    invalid_forecast = False
    calls = 0

    def source_lap(s):
        vertices = context.vertices.copy()
        offsets = offsets_for(s)
        vertices[: len(offsets)] += offsets
        return calculate_laplacian_coordinates(vertices, adjacency)

    def score(q, s):
        points = r._get_robot_link_positions(q, list(r.laplacian_match_links.values()))
        actual_lap = calculate_laplacian_coordinates(np.vstack([points, objects]), adjacency)
        value = r.laplacian_weights * np.sum((actual_lap - source_lap(s)) ** 2)
        qa = q[r.q_a_indices]
        value += _quadratic(r.Q_diag, qa) + _quadratic(r.smooth_weight, qa - previous[r.q_a_indices])
        if nominal is not None and len(r.track_nominal_indices):
            idx = np.array(r.track_nominal_indices, dtype=int)
            weight = (
                r.w_nominal_tracking_init
                if original
                else r.w_nominal_tracking_init * np.exp(-frame / r.nominal_tracking_tau)
            )
            value += weight * np.sum((qa[idx] - nominal[idx]) ** 2)
        target = target_for(s)
        com, feet = r._balance_kinematics.forward(q)
        if target is not None:
            for side in (0, 1):
                if target.soft_xy_sides[side]:
                    mask = np.array([foot_side(name) for name in r.foot_links]) == side
                    value += cfg.ik_swing_weight * np.sum((feet[mask, :2] - target.feet[mask, :2]) ** 2)
        capture = np.nan
        if active:
            temporary = history.copy()
            temporary[frame] = com
            velocity = causal_velocity(temporary, frame, 1 / cfg.fps)
            prediction, terminal = state_forecast(
                preview, temporary, frame, phase.start, com, velocity, ground_height=cfg.ground_height
            )
            polygon = phase.points.copy()
            polygon[:, :2] += s
            residual = capture_residual(prediction, sole_polygon(polygon, cfg.support_margin), cfg.xcom_support_padding)
            capture = np.linalg.norm(residual)
            value += cfg.balance_distance_weight * capture**2 + foot_weight * np.sum(s**2)
        violation = _hard_error(r, q, target, previous_feet, None, frame)
        if active:
            violation = max(
                violation,
                np.linalg.norm(s) - cfg.max_step_adjustment,
                np.linalg.norm(phase.points[:, :2].mean(axis=0) + s - terminal[:2]) - cfg.max_leg_reach_xy,
            )
            for difference, coefficient in swing_differences:
                step = difference.copy()
                step[:2] += coefficient * s
                violation = max(violation, np.linalg.norm(step) - cfg.max_swing_speed / cfg.fps)
        return float(value), max(0.0, float(violation)), capture

    try:
        current = score(pose, shift)
    except ValueError:
        active = False
        invalid_forecast = True
        current = score(pose, shift)
    best = (pose.copy(), shift.copy(), current) if current[1] <= 1e-9 else None
    for iteration in range(min(10, cfg.max_iterations)):
        calls = iteration + 1
        target = target_for(shift)
        lap = source_lap(shift)
        step = None
        if active:
            try:
                com, jac = r._balance_kinematics.com_jacobian(pose, r.q_a_indices)
                temporary = history.copy()
                temporary[frame] = com
                velocity = causal_velocity(temporary, frame, 1 / cfg.fps)
                residual, jq, js, terminal, terminal_jac = coupled_capture_model(
                    preview, temporary, frame, phase.start, com, velocity, jac, phase.points, shift, cfg
                )
                source_jac = np.column_stack(
                    [
                        (
                            source_lap(shift + np.eye(2)[axis] * cfg.socp_fd_step)
                            - source_lap(shift - np.eye(2)[axis] * cfg.socp_fd_step)
                        ).reshape(-1)
                        / (2 * cfg.socp_fd_step)
                        for axis in (0, 1)
                    ]
                )
                eps = cfg.socp_fd_step
                foot_jac = np.stack(
                    [
                        (
                            target_for(shift + np.eye(2)[axis] * eps).feet[:, :2]
                            - target_for(shift - np.eye(2)[axis] * eps).feet[:, :2]
                        )
                        / (2 * eps)
                        for axis in (0, 1)
                    ],
                    axis=-1,
                )
                step = JointStep(
                    source_jac,
                    foot_jac,
                    residual,
                    jq,
                    js,
                    shift,
                    radius,
                    cfg,
                    foot_weight,
                    phase.points[:, :2].mean(axis=0),
                    terminal,
                    terminal_jac,
                    list(swing_differences),
                    q_radius=r.step_size * min(1.0, radius / cfg.socp_step_size),
                )
            except (ValueError, RuntimeError):
                # Invalid VHIP is logged, never clamped or replaced by LIPM.
                invalid_forecast = True
                active = False
                current = score(pose, shift)
                best = (pose.copy(), shift.copy(), current) if current[1] <= 1e-9 else None
        try:
            trial, _ = r.solve_single_iteration(
                q_locked=locked,
                q_a_n_last=pose[r.q_a_indices],
                q_t_last=previous,
                target_laplacian=lap,
                adj_list=adjacency,
                obj_pts_local=objects,
                foot_sticking={
                    "L_Toe": bool(target.contacts[0]) if target else False,
                    "R_Toe": bool(target.contacts[1]) if target else False,
                },
                frame_idx=frame,
                balance_target=target,
                w_nominal_tracking=r.w_nominal_tracking_init
                if original
                else r.w_nominal_tracking_init * np.exp(-frame / r.nominal_tracking_tau),
                q_a_nominal=nominal,
                coupled_step=step,
            )
            trial_shift = shift + step.solution if step is not None else shift.copy()
            result = score(trial, trial_shift)
            merit = result[0] + 1e8 * result[1] ** 2
            current_merit = current[0] + 1e8 * current[1] ** 2
            accepted = merit < current_merit - 1e-10
            if accepted:
                pose, shift, current = trial, trial_shift, result
            if result[1] <= 1e-9 and (best is None or result[0] < best[2][0]):
                best = (trial.copy(), trial_shift.copy(), result)
            if not accepted:
                rejected += 1
                radius = max(cfg.socp_min_step, radius / 2)
            logging.getLogger(__name__).info(
                "%s frame=%d iteration=%d/10 accepted=%s capture=%s objective=%.6g "
                "hard_excess=%.6g merit=%.6g baseline=%.6g radius=%.5g",
                "JOINT-SOCP" if step is not None else "OMNI-FALLBACK",
                frame,
                iteration + 1,
                accepted,
                result[2],
                result[0],
                result[1],
                merit,
                current_merit,
                radius,
            )
            if accepted and result[1] <= 1e-9 and abs(current_merit - merit) < 1e-7:
                break
        except (RuntimeError, ValueError, cp.error.SolverError) as exc:
            rejected += 1
            radius = max(cfg.socp_min_step, radius / 2)
            logging.getLogger(__name__).info(
                "%s frame=%d iteration=%d rejected: %s",
                "JOINT-SOCP" if step is not None else "OMNI-FALLBACK",
                frame,
                iteration + 1,
                exc,
            )
    return best, calls, rejected, invalid_forecast


class CoupledInteractionMeshRetargeter(InteractionMeshRetargeter):
    """Opt-in retargeter; the original class and runners keep their old behaviour."""

    def _refine_balance(  # noqa: PLR0917
        self, motion, contexts, foot_sticking_sequences, q_locked_list, q_nominal_list, original, **callbacks
    ):
        return refine_coupled(
            self, motion, contexts, foot_sticking_sequences, q_locked_list, q_nominal_list, original, **callbacks
        )


def refine_coupled(  # noqa: PLR0917
    r,
    motion,
    contexts,
    foot_sticking_sequences,
    locked,
    nominal,
    original,
    *,
    human_preview=None,
    on_commit=None,
    **_callbacks,
):
    if human_preview is None:
        raise ValueError("Joint IK-SOCP requires human lookahead; do not pass --resume-retargeted")
    cfg = r.balance
    count = len(motion)
    names = list(r.laplacian_match_links)
    sides = np.array([foot_side(name) for name in r.foot_links])
    zeros = np.zeros((len(names), 3))
    lap, adjacency, objects = contexts[0].target_point_offsets(zeros)
    first, initial_cost = r.iterate(
        q_locked=locked[0],
        q_n=motion[0].copy(),
        q_t_last=motion[0].copy(),
        target_laplacian=lap,
        adj_list=adjacency,
        obj_pts_local=objects,
        foot_sticking={"L_Toe": False, "R_Toe": False},
        n_iter=50,
        frame_idx=0,
        init_t=True,
    )
    seeds = motion.copy()
    seeds[:] = first
    seeds[:, :2] += motion[:, :2] - motion[0, :2]
    seed_com, seed_feet = r._balance_kinematics.trajectory(seeds)
    reference = r._human_reference_feet(seeds, seed_feet, contexts, sides)
    schedule = BalanceSchedule(
        reference,
        contact_mask(foot_sticking_sequences),
        sides,
        cfg,
        r._balance_kinematics.marker_heights,
        allow_flight=True,
    )
    output = seeds.copy()
    history = seed_com.copy()
    actual_feet = seed_feet.copy()
    before = seeds.copy()
    targets = schedule.base_feet.copy()
    planned_targets = targets.copy()
    shifts = np.zeros((len(schedule.phases), 2))
    planned = np.zeros(len(shifts), dtype=bool)
    anchors = {}
    costs = np.full(count, np.nan)
    iterations = np.zeros(count, dtype=int)
    triggered = np.zeros(count, dtype=bool)
    edited = np.zeros(count, dtype=bool)
    failed = np.zeros(count, dtype=bool)
    invalid = np.zeros(count, dtype=bool)
    rejected = np.zeros(count, dtype=int)
    distances = np.full(count, np.nan)
    capture = np.full(count, np.nan)
    fallback = np.full(count, "none", dtype="U32")
    with logging_redirect_tqdm(), tqdm(total=count, desc="Retargeting joint IK-SOCP", unit="frame") as progress:
        for frame in range(count):
            previous = output[frame - 1] if frame else first
            before[frame] = previous
            flight = not schedule.supported[frame]
            resumed = frame > 0 and not schedule.supported[frame - 1] and not flight
            upcoming = next_touchdown(schedule, frame)
            search_phase = None
            if frame and not flight and not resumed and upcoming is not None:
                touchdown, phase_id = upcoming
                side = schedule.phases[phase_id].side
                if (
                    touchdown - frame <= cfg.touchdown_search_window_frames
                    and not schedule.contacts[frame, side]
                    and schedule.supported[frame : touchdown + 1].all()
                ):
                    velocity = causal_velocity(history, frame - 1, 1 / cfg.fps)
                    xi = history[frame - 1, :2] + velocity[:2] / np.sqrt(
                        9.81 / (history[frame - 1, 2] - cfg.ground_height)
                    )
                    try:
                        polygon = schedule.actual_support(frame, actual_feet[frame - 1])
                        distances[frame] = max(0.0, outside_support(xi, polygon) - cfg.xcom_support_padding)
                        if distances[frame] > cfg.xcom_trigger_threshold:
                            search_phase = phase_id
                            triggered[frame] = True
                    except ValueError:
                        invalid[frame] = True

            def phase_shift(index, s, search_phase=search_phase):
                return s if index == search_phase else shifts[index]

            def goals_for(  # noqa: PLR0917
                s, frame=frame, upcoming=upcoming, flight=flight, search_phase=search_phase, phase_shift=phase_shift
            ):
                goals = reference[frame].copy()
                hard = np.zeros(2, dtype=bool)
                soft = np.zeros(2, dtype=bool)
                landing = np.zeros(2, dtype=bool)
                offsets = zeros.copy()
                swing_side, displacement = -1, np.zeros(2)
                if upcoming is not None and not flight:
                    td, index = upcoming
                    side = schedule.phases[index].side
                    if (
                        (planned[index] or index == search_phase)
                        and td - frame <= 10
                        and not schedule.contacts[frame, side]
                    ):
                        beta = np.clip((frame - (td - 10) + 1) / 10, 0, 1)
                        displacement = beta * phase_shift(index, s)
                        swing_side = side
                        goals[sides == side, :2] += displacement
                        soft[side] = True
                for side in (0, 1):
                    index = schedule.phase_ids[frame, side]
                    if index < 0:
                        continue
                    mask = sides == side
                    if index in anchors:
                        hard[side] = True
                        goals[mask] = anchors[index]
                    elif planned[index]:
                        landing[side] = soft[side] = True
                        goals[mask] = schedule.phases[index].points
                        goals[mask, :2] += shifts[index]
                        swing_side, displacement = side, shifts[index]
                offsets = graded_source_offsets(names, swing_side, displacement, hard, cfg.leg_stance_shift_ratio)
                for side in (0, 1):
                    if hard[side]:
                        mask = sides == side
                        held = goals[mask, :2].mean(axis=0) - reference[frame, mask, :2].mean(axis=0)
                        offsets = hold_planted_source_offsets(offsets, names, side, held)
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
                return target, offsets

            initial_shift = shifts[search_phase].copy() if search_phase is not None else np.zeros(2)
            if frame == 0:
                pose, cost = first, initial_cost
            elif flight:
                lap, adjacency, objects = contexts[frame].target_point_offsets(zeros)
                pose, cost = r.iterate(
                    q_locked=locked[frame],
                    q_n=previous.copy(),
                    q_t_last=previous.copy(),
                    target_laplacian=lap,
                    adj_list=adjacency,
                    obj_pts_local=objects,
                    foot_sticking={"L_Toe": False, "R_Toe": False},
                    n_iter=min(10, cfg.max_iterations),
                    frame_idx=frame,
                )
                fallback[frame] = "flight_omni"
            elif search_phase is None:
                # Strict dispatch: no foot variable, VHIP Jacobian or joint
                # search loop when the gate/window did not activate.
                target, fixed_offsets = goals_for(initial_shift)
                lap, adjacency, objects = contexts[frame].target_point_offsets(fixed_offsets)
                try:
                    pose, cost = r.iterate(
                        q_locked=locked[frame],
                        q_n=previous.copy(),
                        q_t_last=previous.copy(),
                        target_laplacian=lap,
                        adj_list=adjacency,
                        obj_pts_local=objects,
                        foot_sticking={
                            "L_Toe": bool(schedule.contacts[frame, 0]),
                            "R_Toe": bool(schedule.contacts[frame, 1]),
                        },
                        n_iter=min(10, cfg.ik_iterations),
                        frame_idx=frame,
                        balance_target=target,
                        w_nominal_tracking=r.w_nominal_tracking_init
                        if original
                        else r.w_nominal_tracking_init * np.exp(-frame / r.nominal_tracking_tau),
                        q_a_nominal=None if nominal is None else nominal[frame, r.q_a_indices],
                    )
                    error = _hard_error(r, pose, target, actual_feet[frame - 1], None, frame)
                    if error > 1e-9:
                        raise RuntimeError(f"Ordinary Omni contact excess={error:.6f} m")
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    pose, cost = previous.copy(), np.nan
                    failed[frame] = True
                    fallback[frame] = "ordinary_omni_anchor_failure"
                    progress.write(f"Frame {frame}: ordinary Omni failed: {exc}")
            else:
                differences = []
                if search_phase is not None:
                    zero, coefficients = candidate_template(
                        schedule, frame, search_phase, targets, reference, actual_feet[frame - 1]
                    )
                    mask = sides == schedule.phases[search_phase].side
                    if frame:
                        zero[frame - 1, mask] = actual_feet[frame - 1, mask]
                    for k in range(max(1, frame), schedule.phases[search_phase].start + 1):
                        differences.extend(
                            (point.copy(), coefficients[k] - coefficients[k - 1])
                            for point in zero[k, mask] - zero[k - 1, mask]
                        )
                best, n_calls, n_rejected, bad_prediction = solve_frame(
                    r,
                    previous,
                    previous,
                    locked[frame],
                    contexts[frame],
                    frame,
                    lambda s: goals_for(s)[0],
                    lambda s: goals_for(s)[1],
                    history,
                    human_preview,
                    schedule.phases[search_phase] if search_phase is not None else None,
                    initial_shift,
                    None if nominal is None else nominal[frame, r.q_a_indices],
                    original,
                    swing_differences=differences,
                    previous_edited=bool(frame and edited[frame - 1]),
                )
                iterations[frame], rejected[frame] = n_calls, n_rejected
                invalid[frame] |= bad_prediction
                if best is None:
                    pose, cost = previous.copy(), np.nan
                    failed[frame] = True
                    fallback[frame] = "no_feasible_joint_iterate"
                else:
                    pose, accepted_shift, result = best
                    cost, capture[frame] = result[0], result[2]
                    if search_phase is not None:
                        edited[frame] = np.linalg.norm(accepted_shift - shifts[search_phase]) > 1e-7
                        planned[search_phase] |= edited[frame]
                        shifts[search_phase] = accepted_shift
            output[frame], costs[frame] = pose, cost
            history[frame], actual_feet[frame] = r._balance_kinematics.forward(pose)
            target, _ = goals_for(shifts[search_phase] if search_phase is not None else initial_shift)
            planned_targets[frame] = target.feet if target is not None else reference[frame]
            targets[frame] = planned_targets[frame]
            for side in (0, 1):
                index = schedule.phase_ids[frame, side]
                if index >= 0:
                    mask = sides == side
                    if index not in anchors:
                        anchors[index] = actual_feet[frame, mask].copy()
                    targets[frame, mask] = anchors[index]
            if on_commit is not None:
                on_commit(frame, pose.copy())
            if flight:
                stage = "FLIGHT | Omni only; no foot search"
            elif search_phase is None:
                stage = "OMNI | no foot search (gate/window inactive)"
            elif invalid[frame]:
                stage = f"BALANCE prediction unavailable | plan held; attempts={iterations[frame]}"
            else:
                stage = f"BALANCE | foot search dq+ds; iteration={iterations[frame]}/10"
            progress.set_postfix_str(f"frame={frame} {stage}")
            progress.update(1)
    xi = np.full((count, 2), np.nan)
    zmp = np.full_like(xi, np.nan)
    try:
        _, xi, zmp = motion_states(
            history, 1 / cfg.fps, history[:, 2] - cfg.ground_height, model="vhip", support_mask=schedule.supported
        )
        errors = balance_errors(history, actual_feet, targets, schedule, cfg, 0, count - 1, fixed_stance_center=True)
        for index in np.flatnonzero(planned):
            phase = schedule.phases[index]
            polygon = sole_polygon(actual_feet[phase.start, sides == phase.side], cfg.support_margin)
            errors["capture_error"] = max(
                errors["capture_error"], outside_support(xi[phase.start], polygon) - cfg.xcom_support_padding
            )
        converged = bool(balance_converged(errors, cfg) and schedule.supported.any() and not failed.any())
    except ValueError:
        errors = {"invalid_vhip_or_hull": np.nan}
        converged = False
    return output, {
        "qpos_before_balance": before,
        "qpos_before_balance_kind": "pre_ik_seed",
        "balance_frame_flow": "joint_current_ik_foot_socp",
        "balance_optimizer": "joint_socp",
        "balance_joint_solver_costs": costs,
        "balance_frame_iterations": iterations,
        "balance_iterations": int(iterations.max()),
        "balance_total_iterations": int(iterations.sum()),
        "balance_touchdown_predictor": "vhip",
        "balance_candidate_validation": "actual_current_fk_then_vhip",
        "balance_velocity_source": "causal_robot_history",
        "balance_human_preview_proxy": human_preview.proxy,
        "balance_human_preview_weights": human_preview.weights,
        "balance_joint_rejected_steps": rejected,
        "balance_joint_invalid_forecast": invalid,
        "balance_triggered_frames": triggered,
        "balance_joint_search_frames": triggered.copy(),
        "balance_ordinary_omni_frames": ~triggered,
        "balance_edited_frames": edited,
        "balance_trigger_distances": distances,
        "balance_plan_execution_failed": failed,
        "balance_motion_fallback": fallback,
        "balance_flight_frames": ~schedule.supported,
        "balance_resume_frames": schedule.supported & np.r_[False, ~schedule.supported[:-1]],
        "balance_contacts": schedule.contacts,
        "balance_com": history,
        "balance_feet_before": reference,
        "balance_feet_after": actual_feet,
        "balance_foot_sides": sides,
        "balance_foot_links": np.asarray(list(r.foot_links)),
        "balance_foot_targets": planned_targets,
        "balance_execution_foot_targets": targets,
        "balance_contact_phases": np.asarray([(p.side, p.start, p.end) for p in schedule.phases], dtype=int).reshape(
            -1, 3
        ),
        "balance_planned_phases": planned,
        "balance_phase_shifts": shifts,
        "balance_joint_capture_distances": capture,
        "balance_ground_height": cfg.ground_height,
        "balance_support_margin": cfg.support_margin,
        "balance_xcom_support_padding": cfg.xcom_support_padding,
        "balance_xcom_trigger_threshold": cfg.xcom_trigger_threshold,
        "balance_converged": converged,
        "balance_convergence_scope": "actual_fk_supported_frames",
        "balance_final_error_names": np.array(list(errors)),
        "balance_final_errors": np.array(list(errors.values())),
        "balance_xcom": xi,
        "balance_zmp": zmp,
        "balance_diagnostic_valid_frames": schedule.supported & np.isfinite(zmp).all(axis=1),
        "balance_ik_scope": "current_frame_only",
        "balance_flight_policy": "original_omni_no_balance",
        "balance_stance_mode": "fixed_landing_center_free_yaw",
    }
