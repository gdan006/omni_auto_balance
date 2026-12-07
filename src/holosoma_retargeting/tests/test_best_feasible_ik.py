"""Retain solved current-frame IK iterates without accepting a drifting stance."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance import BalanceTarget
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


def run_iterates(sequence, *, retain=True, physical_violation=None):
    sequence = iter(sequence)
    calls = []

    def solve(**kwargs):
        calls.append(kwargs["frame_idx"])
        result = next(sequence)
        if isinstance(result, Exception):
            raise result
        pose, cost = result
        return np.array(pose, dtype=float), cost

    def forward(q):
        return np.array([0, 0, 0.7]), np.array([[q[0], 0.1, q[2]], [0, -0.1, 0]])

    r = SimpleNamespace(
        q_a_indices=np.arange(3),
        foot_links=["left_foot", "right_foot"],
        balance=BalanceConfig(),
        _balance_kinematics=SimpleNamespace(forward=forward),
        solve_single_iteration=solve,
        _self_collision_enabled=physical_violation is not None,
        _configuration_kinematic_violation=physical_violation,
    )
    target = BalanceTarget(
        None,
        np.array([[0, 0.1, 0], [0, -0.1, 0]]),
        np.array([True, False]),
        fixed_stance_center=True,
        relative_stance=True,
    )
    result = InteractionMeshRetargeter.iterate(
        r,
        q_locked=np.zeros(3),
        q_n=np.zeros(3),
        q_t_last=np.zeros(3),
        target_laplacian=np.zeros((2, 3)),
        adj_list=[],
        obj_pts_local=np.empty((0, 3)),
        foot_sticking={},
        frame_idx=42,
        n_iter=3,
        balance_target=target,
        retain_best_feasible=retain,
    )
    assert calls == [42] * len(calls)  # No past or future frame IK.
    return result


def test_solver_failure_keeps_best_solved_iterate_in_this_frame():
    pose, cost = run_iterates([([0, 1, 0], 5), ([0, 2, 0], 2), RuntimeError("infeasible")])
    np.testing.assert_array_equal(pose, [0, 2, 0])
    assert cost == 2


def test_drifting_final_iterate_does_not_replace_feasible_earlier_one():
    pose, cost = run_iterates([([0, 1, 0], 5), ([0, 2, 0], 2), ([0.02, 3, 0], 0.1)])
    np.testing.assert_array_equal(pose, [0, 2, 0])
    assert cost == 2


def test_keep_lowest_cost_accepted_iterate_not_just_the_last():
    pose, cost = run_iterates([([0, 1, 0], 1), ([0, 2, 0], 2), ([0, 3, 0], 3)])
    np.testing.assert_array_equal(pose, [0, 1, 0])
    assert cost == 1


def test_no_feasible_iterate_does_not_accept_a_sliding_foot():
    with pytest.raises(RuntimeError, match="No accepted current-frame IK iterate"):
        run_iterates([([0.02, 1, 0], 5), ([0.03, 2, 0], 2), ([0.04, 3, 0], 1)])


def test_no_solved_iterate_still_reports_solver_failure():
    with pytest.raises(RuntimeError, match="infeasible"):
        run_iterates([RuntimeError("infeasible")])


def test_original_omni_default_does_not_swallow_solver_failure():
    with pytest.raises(RuntimeError, match="infeasible"):
        run_iterates([([0, 1, 0], 5), RuntimeError("infeasible")], retain=False)


def test_lower_cost_colliding_pose_does_not_replace_a_safe_iterate():
    pose, cost = run_iterates(
        [([0, 1, 0], 5), ([0, 2, 0], 1), ([0, 3, 0], 0.1)],
        physical_violation=lambda q, frame: 0.03 if q[1] > 1 else 0,
    )
    np.testing.assert_array_equal(pose, [0, 1, 0])
    assert cost == 5


def test_nominal_omni_with_self_collision_also_keeps_a_physically_valid_pose():
    pose, cost = run_iterates(
        [([0, 1, 0], 5), ([0, 2, 0], 1), RuntimeError("infeasible")], retain=False,
        physical_violation=lambda q, frame: 0.03 if q[1] > 1 else 0,
    )
    np.testing.assert_array_equal(pose, [0, 1, 0])
    assert cost == 5


def test_no_physically_valid_iterate_is_reported_as_a_success():
    with pytest.raises(RuntimeError, match="collision/joint/hull violation"):
        run_iterates([([0, 1, 0], 3), ([0, 2, 0], 2), ([0, 3, 0], 1)],
                     physical_violation=lambda q, frame: 0.01)


def test_small_nonlinear_fk_residual_is_compensated_inside_the_same_frame():
    calls = []
    r = SimpleNamespace(q_a_indices=np.arange(3), foot_links=[], _self_collision_enabled=True)

    def solve(**kwargs):
        margins = kwargs.get("constraint_margins", {})
        calls.append((kwargs["frame_idx"], margins.copy()))
        compensated = margins.get("non_penetration", 0) >= 2 * 0.000077
        return np.array([2.0 if compensated else 1.0, 0, 0]), 2.0 if compensated else 1.0

    def check(q, frame):
        residual = 0.000077 if q[0] == 1 else 0.0
        r._last_kinematic_residuals = dict(non_penetration=residual, self_collision=0.0,
                                           joint_limits=0.0, support_hull=0.0)
        return residual

    r.solve_single_iteration, r._configuration_kinematic_violation = solve, check
    pose, _ = InteractionMeshRetargeter.iterate(
        r, q_locked=np.zeros(3), q_n=np.zeros(3), q_t_last=np.zeros(3),
        target_laplacian=np.zeros((0, 3)), adj_list=[], obj_pts_local=np.empty((0, 3)),
        foot_sticking={}, frame_idx=116, n_iter=10,
    )
    assert pose[0] == 2 and check(pose, 116) == 0
    assert all(frame == 116 for frame, _ in calls) and len(calls) <= 10
    assert calls[0][1] == {} and calls[1][1]["non_penetration"] == pytest.approx(.000154)
    assert set(calls[1][1]) == {"non_penetration"}  # Only the failed inequality group changes.


def test_persistent_physical_failure_reports_category_and_frame():
    r = SimpleNamespace(q_a_indices=np.arange(3), foot_links=[], _self_collision_enabled=True)
    r.solve_single_iteration = lambda **_: (np.ones(3), 1.0)

    def check(q, frame):
        r._last_kinematic_residuals = dict(self_collision=.03, non_penetration=0.0,
                                           joint_limits=0.0, support_hull=0.0)
        return .03

    r._configuration_kinematic_violation = check
    with pytest.raises(RuntimeError, match="frame 116") as exc:
        InteractionMeshRetargeter.iterate(
            r, q_locked=np.zeros(3), q_n=np.zeros(3), q_t_last=np.zeros(3),
            target_laplacian=np.zeros((0, 3)), adj_list=[], obj_pts_local=np.empty((0, 3)),
            foot_sticking={}, frame_idx=116, n_iter=10,
        )
    assert "'self_collision': 0.03" in str(exc.value)
    assert "not applicable (nominal IK)" in str(exc.value)


@pytest.mark.parametrize("frame", [0, 116, 908, 3944])
@pytest.mark.parametrize("group", ["self_collision", "non_penetration", "support_hull", "joint_limits"])
def test_fk_compensation_can_exceed_old_ceiling_at_any_frame(frame, group):
    calls = []
    r = SimpleNamespace(q_a_indices=np.arange(3), foot_links=[], _self_collision_enabled=True)
    residual = .0005024018277496427  # Residual reported by the user's frame 908.

    def solve(**kwargs):
        margin = kwargs.get("constraint_margins", {}).get(group, 0.0)
        calls.append((kwargs["frame_idx"], dict(kwargs.get("constraint_margins", {}))))
        return np.array([2.0 if margin >= .0015 else 1.0, 0, 0]), 1.0

    def check(q, frame_idx):
        error = residual if q[0] == 1 else 0.0
        r._last_kinematic_residuals = {group: error}
        return error

    r.solve_single_iteration, r._configuration_kinematic_violation = solve, check
    for repeat in range(2):
        begin = len(calls)
        pose, _ = InteractionMeshRetargeter.iterate(
            r, q_locked=np.zeros(3), q_n=np.zeros(3), q_t_last=np.zeros(3),
            target_laplacian=np.zeros((0, 3)), adj_list=[], obj_pts_local=np.empty((0, 3)),
            foot_sticking={}, frame_idx=frame, n_iter=10,
        )
        current_calls = calls[begin:]
        assert pose[0] == 2 and check(pose, frame) == 0
        assert current_calls[0] == (frame, {})  # No margins leaked from the previous IK call.
        assert len(current_calls) <= 10 and all(t == frame for t, _ in current_calls)
        assert any(margins.get(group, 0) > .001 for _, margins in current_calls)
        assert all(set(margins) <= {group} for _, margins in current_calls)


def test_new_collision_is_relinearized_before_adding_pair_specific_margin():
    calls = []
    pair = ("self", 2, 3)
    r = SimpleNamespace(q_a_indices=np.arange(3), foot_links=[], _self_collision_enabled=True)

    def solve(**kwargs):
        calls.append(dict(kwargs.get("constraint_margins", {})))
        r._linearized_constraint_keys = {"self_collision": set() if len(calls) == 1 else {pair}}
        ready = calls[-1].get(("self_collision", pair), 0) > .001
        return np.array([2.0 if ready else 1.0, 0, 0]), 1.0

    def check(q, frame):
        error = .1 if len(calls) == 1 else .000502 if q[0] == 1 else 0
        r._last_kinematic_residuals = dict(self_collision=error)
        r._last_kinematic_constraint_keys = dict(self_collision=pair)
        return error

    r.solve_single_iteration, r._configuration_kinematic_violation = solve, check
    pose, _ = InteractionMeshRetargeter.iterate(
        r, q_locked=np.zeros(3), q_n=np.zeros(3), q_t_last=np.zeros(3),
        target_laplacian=np.zeros((0, 3)), adj_list=[], obj_pts_local=np.empty((0, 3)),
        foot_sticking={}, frame_idx=908, n_iter=10,
    )
    assert pose[0] == 2 and check(pose, 908) == 0
    assert calls[:2] == [{}, {}]  # The new 10-cm violation did not become a 20-cm buffer.
    assert calls[2] == {("self_collision", pair): pytest.approx(.001004)}
