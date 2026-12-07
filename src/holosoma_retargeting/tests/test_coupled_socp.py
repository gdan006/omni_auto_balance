"""Actual joint decision variables and prediction feedback, not nested future IK."""

import cvxpy as cp
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples import robot_retarget, robot_retarget_joint_socp
from holosoma_retargeting.src.balance_coupled_socp import (
    CoupledInteractionMeshRetargeter,
    JointStep,
    coupled_capture_model,
    state_forecast,
)
from holosoma_retargeting.src.balance_human_preview import HumanMotionPreview


def test_joint_step_uses_both_pose_and_step_in_same_socp():
    cfg = BalanceConfig()
    dq, ds = cp.Variable(1, name="dqa"), cp.Variable(2, name="foot_increment")
    step = JointStep(
        np.zeros((3, 2)),
        np.zeros((8, 2, 2)),
        np.array([0.05, 0.0]),
        np.array([[1.0], [0.0]]),
        -np.eye(2),
        np.zeros(2),
        0.02,
        cfg,
        0.1,
        np.zeros(2),
        np.array([0.0, 0.0, 0.7]),
        np.zeros((3, 1)),
        [],
    )
    costs, constraints = step.formulate(dq, ds)
    problem = cp.Problem(cp.Minimize(cp.sum(costs) + cp.sum_squares(dq)), constraints)
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == cp.OPTIMAL
    assert dq.value[0] < -1e-4 and ds.value[0] > 1e-4
    assert np.linalg.norm(ds.value) <= 0.020001
    assert {v.name() for v in problem.variables()} == {"dqa", "foot_increment"}


def test_prediction_jacobian_includes_actual_ik_com_and_velocity_changes():
    cfg = BalanceConfig()
    dt = 1 / 30
    proxy = np.tile([0.0, 0.0, 0.7], (12, 1))
    preview = HumanMotionPreview(proxy, np.zeros_like(proxy), np.ones(1), dt, 0.2)
    history = proxy.copy()
    frame, touchdown = 3, 8
    c = np.array([0.13, 0.0, 0.7])
    v = np.zeros(3)
    sole = np.array([[-0.06, -0.03, 0], [-0.06, 0.03, 0], [0.06, -0.03, 0], [0.06, 0.03, 0]])
    r, jq, js, _, _ = coupled_capture_model(preview, history, frame, touchdown, c, v, np.eye(3), sole, np.zeros(2), cfg)
    eps = cfg.socp_fd_step / 2
    dc = np.array([eps, 0, 0])
    alpha = 1.5 / dt
    plus = state_forecast(preview, history, frame, touchdown, c + dc, v + alpha * dc)[0]
    minus = state_forecast(preview, history, frame, touchdown, c - dc, v - alpha * dc)[0]
    np.testing.assert_allclose(jq[:, 0], (plus - minus) / (2 * eps), atol=3e-3)
    assert abs(jq[0, 0]) > 1 and np.linalg.norm(js) > 0.5
    assert np.linalg.norm(r) > 0


def test_joint_runner_is_opt_in_and_restores_original_factory_even_on_failure(monkeypatch):
    original = robot_retarget.InteractionMeshRetargeter

    def inspect(cfg):
        assert robot_retarget.InteractionMeshRetargeter is CoupledInteractionMeshRetargeter
        assert cfg.retargeter.balance.preview_source == "human"
        assert cfg.retargeter.balance.placement_optimizer == "socp"
        assert not hasattr(cfg.retargeter.balance, "xcom_hull_weight")
        raise RuntimeError("intentional test failure")

    monkeypatch.setattr(robot_retarget, "main", inspect)
    with pytest.raises(RuntimeError, match="intentional"):
        robot_retarget_joint_socp.run(RetargetingConfig())
    assert robot_retarget.InteractionMeshRetargeter is original
