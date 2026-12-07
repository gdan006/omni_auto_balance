"""A single SOCP for both leg chains, with hard stance soles and soft limb points."""

from dataclasses import dataclass

import cvxpy as cp
import mujoco
import numpy as np

from holosoma_retargeting.src.balance_leg_chain import LegChain


@dataclass
class LegTask:
    chain: LegChain
    marker_ids: np.ndarray
    desired_points: np.ndarray
    foot_goal: np.ndarray
    foot_dimensions: int  # 3 = hard stance XYZ, 2 = soft planned XY, 0 = free swing
    point_weight: float
    hard_landing_z: bool = False


def solve_both_legs(r, q, tasks, frame):
    """Both legs are variables together; base/waist/arms never enter the variable."""
    if len(tasks) != 2:
        raise ValueError("Bilateral leg IK requires two leg tasks")
    allowed = np.concatenate([task.chain.qpos_indices for task in tasks])
    dofs = np.concatenate([task.chain.dof_indices for task in tasks])
    if len(np.unique(allowed)) != len(allowed):
        raise ValueError("Leg chains overlap; refusing to optimize shared/base joints")
    local = np.array([int(np.flatnonzero(r.q_a_indices == i)[0]) for i in allowed])
    result = q.copy()
    model = r.robot_model
    data = mujoco.MjData(model)
    for iteration in range(r.balance.ik_iterations):
        data.qpos[:] = result
        mujoco.mj_forward(model, data)
        dq = cp.Variable(len(allowed), name="both_leg_increment")
        costs = [1e-3 * cp.sum_squares(dq)]
        swing_residuals = []
        constraints = [cp.norm(dq, 2) <= r.step_size]
        for task in tasks:
            marker_rows = {int(body): row for row, body in enumerate(task.marker_ids)}
            for row, body in enumerate(task.chain.body_ids):
                jac = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, jac, None, int(body))
                predicted = data.xpos[body] + jac[:, dofs] @ dq
                # The stance sole is ONLY a hard anchor; do not pull it back
                # toward the pre-correction Omni trial with a competing cost.
                if not (task.foot_dimensions == 3 and int(body) in marker_rows):
                    costs.append(task.point_weight * cp.sum_squares(predicted - task.desired_points[row]))
                if int(body) in marker_rows and task.foot_dimensions:
                    marker = marker_rows[int(body)]
                    if task.foot_dimensions == 3:
                        constraints.append(cp.abs(predicted - task.foot_goal[marker]) <= r.balance.contact_tolerance)
                    else:
                        swing_residuals.append(predicted[:2] - task.foot_goal[marker, :2])
                    if task.hard_landing_z:
                        constraints.append(
                            cp.abs(predicted[2] - task.foot_goal[marker, 2]) <= r.balance.contact_tolerance
                        )
        if r.activate_joint_limits:
            constraints += [result[allowed] + dq >= r.q_a_lb[local], result[allowed] + dq <= r.q_a_ub[local]]
        jacobians, distances = r._update_jacobians_and_phis_from_q(result)
        for key, distance in distances.items():
            constraints.append(jacobians[key][allowed] @ dq >= -distance - r.penetration_tolerance)
        jacobians, distances = r._compute_self_collision_constraints(frame)
        for key, distance in distances.items():
            constraints.append(jacobians[key][allowed] @ dq >= r._self_collision_tolerance - distance)
        # Lexicographic solve: get as close as possible to the requested foot
        # XY first, then fit soft limb points without sacrificing that result.
        # Only the stance anchor/collision/joint/trust constraints remain hard.
        primary_increment = None
        if swing_residuals:
            foot_vector = cp.hstack(swing_residuals)
            foot_error = cp.sum_squares(foot_vector)
            primary = cp.Problem(cp.Minimize(foot_error), constraints)
            primary.solve(solver=cp.CLARABEL)
            if primary.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or dq.value is None:
                raise RuntimeError(f"Coupled two-leg IK failed: {primary.status}, iteration={iteration + 1}")
            primary_increment = dq.value.copy()
            # This is only numerical optimality tolerance for the secondary
            # cost, not a requirement to reach the requested foot exactly.
            secondary_constraints = constraints + [cp.norm(foot_vector, 2) <= np.sqrt(float(foot_error.value)) + 1e-4]
        else:
            secondary_constraints = constraints
        problem = cp.Problem(cp.Minimize(cp.sum(costs)), secondary_constraints)
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            if primary_increment is None:
                raise
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or dq.value is None:
            if primary_increment is None:
                raise RuntimeError(f"Coupled two-leg IK failed: {problem.status}, iteration={iteration + 1}")
            dq.value = primary_increment
        if (
            primary_increment is not None
            and max(float(np.max(c.violation(), initial=0)) for c in secondary_constraints) > 1e-6
        ):
            dq.value = primary_increment
        violation = max(float(np.max(c.violation(), initial=0)) for c in constraints)
        if violation > 1e-6 or not np.isfinite(dq.value).all():
            if primary_increment is not None:
                dq.value = primary_increment
                violation = max(float(np.max(c.violation(), initial=0)) for c in constraints)
            if violation > 1e-6 or not np.isfinite(dq.value).all():
                raise RuntimeError(f"Coupled two-leg IK constraint residual={violation:.6g}")
        result[allowed] += dq.value
        if np.linalg.norm(dq.value) < 1e-6:
            break
    frozen = np.ones(model.nq, dtype=bool)
    frozen[allowed] = False
    if not np.array_equal(result[frozen], q[frozen]):
        raise RuntimeError("Coupled leg IK changed a frozen base/upper-body value")
    return result
