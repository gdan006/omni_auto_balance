"""Current-frame feasibility repair, with no relaxed constraints or extra IK budget."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


def run_repair(r, count=6):
    return InteractionMeshRetargeter.iterate(
        r, q_locked=np.zeros(3), q_n=np.zeros(3), q_t_last=np.zeros(3),
        target_laplacian=np.zeros((0, 3)), adj_list=[], obj_pts_local=np.empty((0, 3)),
        foot_sticking={}, frame_idx=188, n_iter=count,
    )


def fake_retargeter():
    return SimpleNamespace(
        q_a_indices=np.arange(3), foot_links=[], _self_collision_enabled=True,
        _ik_feasibility_restoration=True,
    )


def test_repair_projects_from_least_violating_pose_and_chooses_nearest_valid_result():
    r = fake_retargeter()
    calls = []
    candidates = [(1, 1), (2, 2), (3, .1), (2.1, 99), (2.2, .01), (2.3, .001)]

    def solve(**kwargs):
        calls.append(kwargs)
        value, cost = candidates[len(calls) - 1]
        return np.array([value, 0, 0]), cost

    def check(q, frame):
        residual = {1: .0002, 2: 1.5077962101710425e-5, 3: .001}.get(q[0], 0)
        r._last_kinematic_residuals = dict(non_penetration=residual)
        return residual

    r.solve_single_iteration, r._configuration_kinematic_violation = solve, check
    pose, cost = run_repair(r)
    assert len(calls) == 6 and all(call["frame_idx"] == 188 for call in calls)
    assert all("feasibility_reference" not in call for call in calls[:3])
    for call in calls[3:]:
        np.testing.assert_array_equal(call["feasibility_reference"], [2, 0, 0])
        assert not call.get("constraint_margins")
    assert calls[2]["constraint_margins"]  # Source phase had accumulated margins.
    np.testing.assert_allclose(pose, [2.1, 0, 0])  # Closest, despite higher Omni cost.
    assert cost == 99


def test_already_feasible_omni_pose_does_not_trigger_repair():
    r = fake_retargeter()
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        return np.array([len(calls), 0, 0], dtype=float), 10 / len(calls)

    r.solve_single_iteration = solve
    r._configuration_kinematic_violation = lambda q, frame: 0
    pose, _ = run_repair(r)
    assert len(calls) == 6 and all("feasibility_reference" not in call for call in calls)
    assert pose[0] == 6


def test_primary_solver_failure_uses_remaining_budget_for_repair():
    r = fake_retargeter()
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return np.array([1., 0, 0]), 1.
        if len(calls) == 2:
            raise RuntimeError("infeasible with accumulated buffer")
        return np.array([1.01, 0, 0]), 2.

    def check(q, frame):
        residual = 1e-5 if q[0] == 1 else 0
        r._last_kinematic_residuals = dict(non_penetration=residual)
        return residual

    r.solve_single_iteration, r._configuration_kinematic_violation = solve, check
    pose, _ = run_repair(r, 4)
    assert len(calls) <= 4 and pose[0] == 1.01
    np.testing.assert_array_equal(calls[2]["feasibility_reference"], [1, 0, 0])
    assert not calls[2].get("constraint_margins")


def test_repair_never_accepts_a_least_violating_but_invalid_pose():
    r = fake_retargeter()
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        return np.ones(3), 1.

    def check(q, frame):
        r._last_kinematic_residuals = dict(non_penetration=1.5e-5)
        return 1.5e-5

    r.solve_single_iteration, r._configuration_kinematic_violation = solve, check
    with pytest.raises(RuntimeError, match="nearest_feasible_repair=True"):
        run_repair(r)
    assert len(calls) == 6 and any("feasibility_reference" in call for call in calls)
