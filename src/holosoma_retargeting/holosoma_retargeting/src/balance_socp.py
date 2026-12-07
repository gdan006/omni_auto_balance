"""Sequential SOCP in the XY foot increment, analogous to Omni Eq. (15).

Taylor expansion about the current foot iterate (Maclaurin in increment dp=0).
The evaluator uses VHIP -> residual; continuous mode also evaluates current-frame
IK, while pre-touchdown mode defers foot IK until the execution frame.
"""

import logging

import cvxpy as cp
import numpy as np


def search_socp(
    evaluate,
    initial,
    cfg,
    seed=None,
    *,
    frame=None,
    rejections=None,
    on_status=None,
    constraints_for=None,
    foot_weight=None,
):
    """Keep the best genuinely evaluated feasible point, never a model-only solution."""
    del seed, rejections  # No population or stochastic optimizer is used.
    weight = cfg.foot_position_weight if foot_weight is None else foot_weight
    radius = cfg.socp_step_size
    history = []
    cache = {}
    best = None

    def sample(point, stage):
        nonlocal best
        key = tuple(np.asarray(point, dtype=float))
        if key not in cache:
            if on_status is not None:
                on_status({"stage": stage})
            cache[key] = evaluate(np.asarray(point, dtype=float).copy())
            candidate = cache[key]
            if candidate is not None and (best is None or candidate.score < best.score):
                best = candidate
        return cache[key]

    def physical_constraints(position):
        if constraints_for is not None:
            return constraints_for(position)
        return [cp.norm(position, 2) <= cfg.max_step_adjustment]

    current = sample(initial, "SOCP baseline")
    if current is None:
        # Deterministic geometric feasibility initialization; never relax F.
        position = cp.Variable(2)
        feasibility = cp.Problem(cp.Minimize(cp.sum_squares(position - initial)), physical_constraints(position))
        try:
            feasibility.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            return None, history
        if feasibility.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return None, history
        current = sample(position.value, "SOCP feasible initialization")
    if current is None:
        logging.getLogger(__name__).info("SOCP frame=%s: no evaluable feasible initial foot position", frame)
        return None, history
    current = best
    for iteration in range(cfg.max_iterations):
        if on_status is not None:
            on_status({"stage": "SOCP linearization", "generation": iteration + 1, "population": 1, "candidate": 1})
        if current.payload["converged"]:
            break
        shift = current.shift.copy()
        residual = np.asarray(current.payload["residual"], dtype=float)
        jacobian = np.zeros((len(residual), 2))
        derivatives_valid = True
        for axis in range(2):
            perturbation = np.zeros(2)
            perturbation[axis] = cfg.socp_fd_step
            plus = sample(shift + perturbation, f"SOCP Jacobian +{axis}")
            minus = sample(shift - perturbation, f"SOCP Jacobian -{axis}")
            if plus is not None and minus is not None:
                jacobian[:, axis] = (plus.payload["residual"] - minus.payload["residual"]) / (2 * cfg.socp_fd_step)
            elif plus is not None:
                jacobian[:, axis] = (plus.payload["residual"] - residual) / cfg.socp_fd_step
            elif minus is not None:
                jacobian[:, axis] = (residual - minus.payload["residual"]) / cfg.socp_fd_step
            else:
                derivatives_valid = False
        accepted = False
        status = "derivative_unavailable"
        if derivatives_valid:
            delta = cp.Variable(2, name="foot_increment")
            epigraph = cp.Variable(nonneg=True, name="objective_epigraph")
            model_residual = residual + jacobian @ delta
            # ||[2z, t-1]|| <= t+1 is exactly t >= ||z||^2.
            vector = cp.hstack(
                [
                    2 * np.sqrt(cfg.balance_distance_weight) * model_residual,
                    2 * np.sqrt(weight) * (shift + delta),
                    epigraph - 1,
                ]
            )
            constraints = physical_constraints(shift + delta) + [
                cp.norm(delta, 2) <= radius,
                cp.SOC(epigraph + 1, vector),
            ]
            problem = cp.Problem(cp.Minimize(epigraph), constraints)
            try:
                problem.solve(solver=cp.CLARABEL)
                status = problem.status
                if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and delta.value is not None:
                    valid = all(np.max(c.violation()) <= 1e-6 for c in constraints)
                    trial = sample(shift + delta.value, "SOCP nonlinear verification") if valid else None
                    if trial is not None and trial.score < current.score:
                        accepted = True
            except cp.error.SolverError:
                status = "solver_error"
        if best.score < current.score:
            accepted = True  # Finite-difference probes are genuine evaluated candidates too.
        current = best
        if not accepted:
            radius = max(cfg.socp_min_step, radius / 2)
        history.append((iteration, 1, 0, int(accepted), best.distance, best.score))
        if on_status is not None:
            on_status(
                {
                    "stage": f"SOCP {status}",
                    "generation": iteration + 1,
                    "population": 1,
                    "candidate": 1,
                    "feasible": int(accepted),
                    "distance": best.distance,
                }
            )
        logging.getLogger(__name__).info(
            "SOCP frame=%s iteration=%d/%d accepted=%s radius=%.6f best_distance=%.6f objective=%.6f",
            frame,
            iteration + 1,
            cfg.max_iterations,
            accepted,
            radius,
            best.distance,
            best.score,
        )
    return best, history
