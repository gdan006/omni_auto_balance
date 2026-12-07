"""Sequential SOCP checks independent of CMA-ES and of the robot IK solver."""

import cvxpy as cp
import numpy as np
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance_ipop import Candidate
from holosoma_retargeting.src.balance_socp import search_socp


def test_socp_first_order_model_reaches_weighted_quadratic_solution():
    cfg = BalanceConfig(max_iterations=10, socp_step_size=0.02, foot_position_weight=0.1)
    goal = np.array([0.04, -0.02])

    def evaluate(s):
        residual = s - goal
        score = float(residual @ residual + cfg.foot_position_weight * (s @ s))
        return Candidate(s.copy(), score, np.linalg.norm(residual), {"residual": residual, "converged": False})

    best, history = search_socp(evaluate, np.zeros(2), cfg)
    np.testing.assert_allclose(best.shift, goal / 1.1, atol=3e-5)
    assert 0 < len(history) <= 10
    assert all(history[i + 1][5] <= history[i][5] for i in range(len(history) - 1))


def test_socp_constraints_reject_outside_reach_and_keep_real_best():
    cfg = BalanceConfig(max_iterations=3)
    calls = []

    def constraints(s):
        return [cp.norm(s) <= 0.03]

    def evaluate(s):
        calls.append(s.copy())
        if np.linalg.norm(s) > 0.030001:
            return None
        residual = s - [0.1, 0]
        return Candidate(
            s.copy(), float(residual @ residual), np.linalg.norm(residual), {"residual": residual, "converged": False}
        )

    best, history = search_socp(evaluate, np.zeros(2), cfg, constraints_for=constraints, foot_weight=0.0)
    assert np.linalg.norm(best.shift) <= 0.030001
    assert best.shift[0] > 0.025
    assert len(history) <= 3
    assert any(np.array_equal(best.shift, sample) for sample in calls)


def test_socp_reports_no_feasible_initial_ik_without_invoking_cma():
    best, history = search_socp(lambda _: None, np.zeros(2), BalanceConfig())
    assert best is None
    assert not history

