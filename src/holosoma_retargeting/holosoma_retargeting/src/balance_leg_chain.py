"""Separate five-frame graded leg IK; base, arms and other leg are frozen per solve."""

from dataclasses import dataclass

import cvxpy as cp
import mujoco
import numpy as np

from holosoma_retargeting.src import balance_late_touchdown as late
from holosoma_retargeting.src.balance_late_touchdown import next_touchdown

LEAD_FRAMES = 5


@dataclass
class LegChain:
    body_ids: np.ndarray
    qpos_indices: np.ndarray
    dof_indices: np.ndarray
    weights: np.ndarray


def identify_leg(model, marker_ids, q):
    """Find only the hip-to-foot branch, independent of joint naming conventions."""
    root_joints = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if len(root_joints) != 1:
        raise ValueError("Leg-only IK requires one floating robot root")
    root = int(model.jnt_bodyid[root_joints[0]])
    bodies = set()
    for marker in marker_ids:
        body = int(marker)
        while body != root:
            if body == 0:
                raise ValueError("Foot marker is not a descendant of the floating robot")
            bodies.add(body)
            body = int(model.body_parentid[body])
    hip = [body for body in bodies if model.body_parentid[body] == root]
    if len(hip) != 1:
        raise ValueError("Foot markers must belong to exactly one leg branch")
    joint_ids = [j for j in range(model.njnt) if model.jnt_bodyid[j] in bodies]
    if not joint_ids or any(
        int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        for j in joint_ids
    ):
        raise ValueError("Leg-only IK requires scalar hinge/slide joints on the hip-to-foot chain")
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    # Arc length along the parent chain yields monotonic anatomical weights.
    lengths = {hip[0]: 0.0}
    ordered = sorted(bodies)  # MuJoCo parents precede children.
    for body in ordered:
        if body != hip[0]:
            parent = int(model.body_parentid[body])
            lengths[body] = lengths[parent] + float(np.linalg.norm(data.xpos[body] - data.xpos[parent]))
    scale = max(float(np.mean([lengths[int(body)] for body in marker_ids])), 1e-8)
    weights = np.array([min(1.0, lengths[body] / scale) ** 2 for body in ordered])
    weights[np.isin(ordered, marker_ids)] = 1.0
    return LegChain(
        np.asarray(ordered), model.jnt_qposadr[joint_ids].copy(), model.jnt_dofadr[joint_ids].copy(), weights
    )


def search_window(schedule, frame, window):
    return late.search_window(schedule, frame, window)


def execution_sides(schedule, planned, frame, *, lead_frames=LEAD_FRAMES):
    sides = np.zeros(2, dtype=bool)
    for side in (0, 1):
        active = schedule.phase_ids[frame, side]
        sides[side] = active >= 0 and planned[active]
    upcoming = next_touchdown(schedule, frame)
    if upcoming is not None:
        touchdown, index = upcoming
        side = schedule.phases[index].side
        if touchdown - frame <= lead_frames and not schedule.contacts[frame, side] and planned[index]:
            sides[side] = True
    return sides


def candidate_template(  # noqa: PLR0917
    schedule, frame, phase_index, targets, nominal_feet, actual_feet, *, lead_frames=LEAD_FRAMES
):
    phase = schedule.phases[phase_index]
    if next_touchdown(schedule, frame) != (phase.start, phase_index) or schedule.contacts[frame, phase.side]:
        raise ValueError("Only the next swinging foot may receive a graded leg plan")
    zero = targets.copy()
    coef = np.zeros(len(targets))
    markers = schedule.sides == phase.side
    start = max(frame, phase.start - lead_frames)
    zero[frame : phase.start, markers] = nominal_feet[frame : phase.start, markers]
    zero[frame, markers] = actual_feet[markers]
    destination = phase.points[:, :2].mean(axis=0)
    for k in range(start, phase.start):
        fraction = (k - start + 1) / (phase.start - start)
        anchor = actual_feet[markers] if frame >= phase.start - lead_frames else nominal_feet[k, markers]
        zero[k, markers, :2] = anchor[:, :2] + fraction * (destination - anchor[:, :2].mean(axis=0))
        coef[k] = fraction
    zero[phase.start : phase.end + 1, markers] = phase.points
    coef[phase.start : phase.end + 1] = 1.0
    for side in (0, 1):
        active = schedule.phase_ids[frame, side]
        if active >= 0:
            zero[frame : schedule.phases[active].end + 1, schedule.sides == side] = actual_feet[schedule.sides == side]
    return zero, coef


def solve_leg(r, q, marker_ids, foot_goal, stance, frame, *, point_offsets=None):  # noqa: PLR0917
    """Sequential SOCP in scalar joints of ONE leg, with graded Cartesian targets."""
    model = r.robot_model
    chain = identify_leg(model, marker_ids, q)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    delta = foot_goal[:, :2].mean(axis=0) - data.xpos[marker_ids, :2].mean(axis=0)
    desired = data.xpos[chain.body_ids].copy()
    if point_offsets is None:
        desired[:, :2] += chain.weights[:, None] * delta
    else:
        offsets = np.asarray(point_offsets)
        if offsets.shape != desired.shape or not np.isfinite(offsets).all():
            raise ValueError("Invalid graded leg point offsets")
        desired += offsets
    result = q.copy()
    marker_rows = [int(np.flatnonzero(chain.body_ids == body)[0]) for body in marker_ids]
    allowed = chain.qpos_indices
    local = np.array([int(np.flatnonzero(r.q_a_indices == index)[0]) for index in allowed])
    for _ in range(r.balance.ik_iterations):
        data.qpos[:] = result
        mujoco.mj_forward(model, data)
        dq = cp.Variable(len(allowed))
        costs, constraints = [], [cp.norm(dq, 2) <= r.step_size]
        for row, body in enumerate(chain.body_ids):
            jac = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, jac, None, int(body))
            predicted = data.xpos[body] + jac[:, chain.dof_indices] @ dq
            costs.append(cp.sum_squares(predicted - desired[row]))
            if row in marker_rows:
                marker = marker_rows.index(row)
                dimension = 3 if stance else 2
                constraints.append(
                    cp.abs(predicted[:dimension] - foot_goal[marker, :dimension]) <= r.balance.contact_tolerance
                )
        if r.activate_joint_limits:
            constraints += [result[allowed] + dq >= r.q_a_lb[local], result[allowed] + dq <= r.q_a_ub[local]]
        # Use the existing Omni collision model, evaluated at the current leg pose.
        jacobians, distances = r._update_jacobians_and_phis_from_q(result)
        for key, distance in distances.items():
            constraints.append(jacobians[key][allowed] @ dq >= -distance - r.penetration_tolerance)
        jacobians, distances = r._compute_self_collision_constraints(frame)
        for key, distance in distances.items():
            constraints.append(jacobians[key][allowed] @ dq >= r._self_collision_tolerance - distance)
        problem = cp.Problem(cp.Minimize(cp.sum(costs) + 1e-3 * cp.sum_squares(dq)), constraints)
        problem.solve(solver=cp.CLARABEL)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Leg-only IK failed: {problem.status}")
        result[allowed] += dq.value
        if np.linalg.norm(dq.value) < 1e-6:
            break
    frozen = np.ones(model.nq, dtype=bool)
    frozen[allowed] = False
    if not np.array_equal(result[frozen], q[frozen]):
        raise RuntimeError("Leg-only IK changed a frozen configuration value")
    return result, chain


def execute(r, frame, motion, targets, sides, schedule, shifts, tracking_sides):  # noqa: PLR0917
    """No future IK. Each leg solve freezes every other configuration value."""
    pose = motion[frame].copy()
    for side in (0, 1):
        if not tracking_sides[side]:
            continue
        markers = sides == side
        _, actual = r._balance_kinematics.forward(pose)
        active = schedule.phase_ids[frame, side]
        if active >= 0:
            goal = targets[frame, markers].copy()
            stance = True
        else:
            touchdown, index = next_touchdown(schedule, frame)
            final = schedule.phases[index].points[:, :2].mean(axis=0) + shifts[index]
            step = (final - actual[markers, :2].mean(axis=0)) / max(1, touchdown - frame)
            goal = actual[markers].copy()
            goal[:, :2] += step
            stance = False
        marker_ids = np.asarray(r._balance_kinematics.foot_ids)[markers]
        pose, _ = solve_leg(r, pose, marker_ids, goal, stance, frame)
        targets[frame, markers] = goal
    com, feet = r._balance_kinematics.forward(pose)
    stance_markers = schedule.contacts[frame, sides]
    tracked = tracking_sides[sides]
    error = max(
        np.max(np.abs(feet[stance_markers] - targets[frame, stance_markers]), initial=0),
        np.max(np.abs(feet[tracked, :2] - targets[frame, tracked, :2]), initial=0),
    )
    return pose, com, feet, float(error)
