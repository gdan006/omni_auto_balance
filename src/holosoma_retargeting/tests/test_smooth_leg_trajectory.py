"""Quintic boundary conditions and final source-leg IK trajectory tracking."""

from types import SimpleNamespace

import cvxpy as cp
import holosoma_retargeting.src.balance_smooth_leg_trajectory as sl
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance_com_hull import CoMHullConfig
from holosoma_retargeting.src.balance_com_hull_double_support import DoubleSupportConfig
from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterConfig


def derivatives(c, s, duration):
    v = sum(i * c[i] * s ** (i - 1) for i in range(1, 6)) / duration
    a = sum(i * (i - 1) * c[i] * s ** (i - 2) for i in range(2, 6)) / duration**2
    return v, a


def test_quintic_matches_all_six_endpoint_conditions():
    p0, p1 = np.array([0.1, -0.1]), np.array([0.4, 0.2])
    v0, v1, a0, a1 = np.array([0.2, -0.3]), np.zeros(2), np.array([0.1, 0.3]), np.zeros(2)
    c = sl.quintic_coefficients(p0, v0, a0, p1, v1, a1, 0.4)
    np.testing.assert_allclose(sl.evaluate_quintic(c, np.array([0, 0.4]), 0.4), [p0, p1], atol=1e-12)
    for s, velocity, acceleration in [(0, v0, a0), (1, v1, a1)]:
        actual_v, actual_a = derivatives(c, s, 0.4)
        np.testing.assert_allclose(actual_v, velocity, atol=1e-12)
        np.testing.assert_allclose(actual_a, acceleration, atol=1e-12)


def sample_paths():
    rect = np.array([[-0.04, -0.03, 0], [-0.04, 0.03, 0], [0.04, -0.03, 0], [0.04, 0.03, 0]])
    feet = np.tile(np.vstack([rect, rect + [0.4, 0, 0]]), (20, 1, 1))
    feet[:, 4:, 0] += np.arange(20)[:, None] * 0.003
    planned = feet.copy()
    planned[10:, 4:, :2] = feet[10, 4:, :2] + [0.10, 0.03]
    sides = np.array([0] * 4 + [1] * 4)
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:10, 1] = False
    changed = np.arange(20) >= 10
    return feet, planned, sides, contacts, changed


def test_path_arrives_at_new_goal_before_contact_and_stays_there():
    feet, planned, sides, contacts, changed = sample_paths()
    paths, active, records = sl.plan_leg_paths(
        feet, planned, sides, contacts, changed, np.zeros(20, dtype=bool), 30, sl.SmoothLegConfig()
    )
    goal = planned[10, 4:, :2].mean(axis=0)
    np.testing.assert_allclose(paths[10:, 1], np.tile(goal, (10, 1)))
    np.testing.assert_allclose(paths[0, 1], feet[0, 4:, :2].mean(axis=0))
    assert active[:10, 1].any() and not active[:, 0].any()
    record = records[0]
    c = np.array(record["coefficients"])
    correction_v, correction_a = derivatives(c, 1, record["duration"])
    np.testing.assert_allclose(correction_v + [0.09, 0], 0, atol=1e-10)
    np.testing.assert_allclose(correction_a, 0, atol=1e-10)
    assert np.linalg.norm(paths[9, 1] - goal) < np.linalg.norm(feet[9, 4:, :2].mean(axis=0) - goal)


def test_no_accepted_foot_change_leaves_nominal_paths_untouched():
    feet, _, sides, contacts, _ = sample_paths()
    paths, active, records = sl.plan_leg_paths(
        feet, feet, sides, contacts, np.zeros(20, dtype=bool), np.zeros(20, dtype=bool), 30, sl.SmoothLegConfig()
    )
    np.testing.assert_allclose(paths[:, 1], feet[:, 4:, :2].mean(axis=1))
    assert not active.any() and records == []


def test_initial_stance_without_swing_does_not_erase_existing_accepted_motion():
    feet, planned, _, _, changed = sample_paths()
    baseline = feet.reshape(20, -1)
    poses = planned.reshape(20, -1)
    r = SimpleNamespace(
        smooth_leg=sl.SmoothLegConfig(),
        balance=BalanceConfig(enable=True),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _balance_kinematics=SimpleNamespace(
            trajectory=lambda motion: (np.tile([0, 0, 0.7], (len(motion), 1)), motion.reshape(-1, 8, 3))
        ),
    )
    result, meta = sl.SmoothLegRetargeter._smooth_leg_pass(
        r,
        poses,
        dict(qpos_before_balance=baseline, balance_com_hull_ds_changed_frames=changed),
        [],
        [{"L_Toe": True, "R_Toe": True}] * 20,
        baseline,
        None,
        True,
    )
    np.testing.assert_array_equal(result, poses)
    assert not meta["balance_smooth_leg_active"].any()


def test_flight_landing_is_not_changed_without_a_supported_swing():
    feet, planned, sides, contacts, changed = sample_paths()
    contacts[9] = False
    _, active, records = sl.plan_leg_paths(
        feet, planned, sides, contacts, changed, np.zeros(20, dtype=bool), 30, sl.SmoothLegConfig()
    )
    assert not active.any()
    assert records[0]["reason"] == "initial_or_flight_landing_kept_nominal"


def test_leg_penalty_targets_correction_not_absolute_motion_speed():
    current = cp.Variable(3)
    target = sl.LegCorrectionTarget(
        np.array([0, 2]), np.array([10, 20]), np.array([0.1, 0.2]), np.array([0.1, 0.2]), 1, 1
    )
    problem = cp.Problem(cp.Minimize(cp.sum(target.costs(current)) + cp.square(current[1])))
    problem.solve(solver=cp.CLARABEL)
    np.testing.assert_allclose(current.value, [10.1, 0, 20.2], atol=1e-8)


@pytest.mark.parametrize("failed_frame", [None, 12])
def test_final_leg_pass_uses_planned_paths_and_preserves_earlier_success(monkeypatch, failed_frame):
    feet, planned, sides, contacts, changed = sample_paths()
    baseline = feet.reshape(20, -1)
    calls = []

    class Kinematics:
        foot_ids = np.arange(8)

        def forward(self, q):
            return np.array([0.2, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, q):
            return np.tile([0.2, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

    def iterate(**kwargs):
        frame = kwargs["frame_idx"]
        calls.append(frame)
        assert kwargs["leg_motion_target"] is not None
        if frame == failed_frame:
            raise RuntimeError("synthetic IK infeasible")
        return kwargs["balance_target"].feet.reshape(-1).copy(), 0

    r = SimpleNamespace(
        smooth_leg=sl.SmoothLegConfig(),
        balance=BalanceConfig(enable=True),
        forward_center=ForwardCenterConfig(),
        com_hull=CoMHullConfig(),
        double_support=DoubleSupportConfig(),
        _balance_kinematics=Kinematics(),
        robot_model=object(),
        q_a_indices=np.arange(24),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        laplacian_match_links=dict.fromkeys(
            ["L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe"]
        ),
        w_nominal_tracking_init=0,
        nominal_tracking_tau=1,
        iterate=iterate,
    )
    monkeypatch.setattr(sl, "identify_leg", lambda *a: SimpleNamespace(qpos_indices=np.array([0, 1, 2])))
    contexts = [SimpleNamespace(target_point_offsets=lambda offsets: (np.zeros((8, 3)), [], np.empty((0, 3))))] * 20
    metadata = dict(
        qpos_before_balance=baseline.copy(),
        balance_com_hull_ds_changed_frames=changed,
        balance_com_hull_ds_fallback_frames=np.zeros(20, dtype=bool),
    )
    output, meta = sl.SmoothLegRetargeter._smooth_leg_pass(
        r,
        planned.reshape(20, -1),
        metadata,
        contexts,
        [{"L_Toe": bool(a), "R_Toe": bool(b)} for a, b in contacts],
        baseline,
        None,
        True,
    )
    assert 0 not in calls
    assert np.max(np.abs(output[9] - baseline[9])) > 0.01
    np.testing.assert_allclose(output[10].reshape(8, 3)[4:, :2].mean(axis=0), planned[10, 4:, :2].mean(axis=0))
    if failed_frame is not None:
        np.testing.assert_array_equal(output[failed_frame], baseline[failed_frame])
        assert np.max(np.abs(output[11] - baseline[11])) > 0.01
        assert len(meta["balance_smooth_leg_failures"]) == 1
    else:
        assert len(meta["balance_smooth_leg_failures"]) == 0


def test_invalid_trajectory_parameters_rejected():
    with pytest.raises(ValueError):
        sl.SmoothLegConfig(lead_frames=1)


def test_real_omni_solver_receives_leg_temporal_cost(tmp_path, monkeypatch):
    from holosoma_retargeting.src.balance import source_foot_sides
    from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext

    bodies, links = [], []
    for side, y in [("left", 0.09), ("right", -0.09)]:
        markers = []
        for i, (x, dy) in enumerate([(-0.06, -0.03), (-0.06, 0.03), (0.06, -0.03), (0.06, 0.03)]):
            name = f"{side}_sole_{i}"
            links.append(name)
            markers.append(f'<body name="{name}" pos="{x} {dy} -.695"/>')
        bodies.append(
            f'<body name="{side}_leg" pos="0 {y} 0"><joint name="{side}_hinge" type="hinge" axis="0 1 0" range="-1 1"/>'
            '<geom type="sphere" size=".03" mass=".1" pos="0 0 -.3"/>' + "".join(markers) + "</body>"
        )
    xml = tmp_path / "robot.xml"
    xml.write_text(
        '<mujoco><compiler angle="radian"/><worldbody><geom name="ground" type="plane" size="2 2 .1"/>'
        '<body name="pelvis"><freejoint/><geom type="sphere" size=".05" mass="1"/>'
        + "".join(bodies)
        + "</body></worldbody></mujoco>"
    )
    mapping = {"pelvis": "pelvis", "L_Toe": links[0], "R_Toe": links[4]}
    constants = SimpleNamespace(
        ROBOT_URDF_FILE=str(xml.with_suffix(".urdf")),
        OBJECT_NAME="ground",
        ROBOT_DOF=2,
        FOOT_STICKING_LINKS=links,
        DEMO_JOINTS=list(mapping),
        JOINTS_MAPPING=mapping,
        MANUAL_LB={},
        MANUAL_UB={},
        MANUAL_COST={},
        NOMINAL_TRACKING_INDICES=[],
    )
    r = sl.SmoothLegRetargeter(constants, None, balance=BalanceConfig(enable=True))
    q = np.array([0, 0, 0.7, 1, 0, 0, 0, 0, 0], dtype=float)
    baseline = np.tile(q, (6, 1))
    planned = baseline.copy()
    planned[3:, 8] = 0.02
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    points = r._get_robot_link_positions(q, list(mapping.values()))
    contexts = [
        SourceBalanceContext(np.vstack([points, ground]), source_foot_sides(list(mapping)), ground) for _ in range(6)
    ]
    _, feet = r._balance_kinematics.trajectory(baseline)
    metadata = dict(qpos_before_balance=baseline, balance_com_hull_ds_changed_frames=np.arange(6) >= 3)
    calls = []
    original_cost = sl.LegCorrectionTarget.costs

    def record_cost(self, current):
        calls.append(self.indices.copy())
        return original_cost(self, current)

    monkeypatch.setattr(sl.LegCorrectionTarget, "costs", record_cost)
    output, meta = r._smooth_leg_pass(
        planned, metadata, contexts, [{"L_Toe": True, "R_Toe": k >= 3} for k in range(6)], baseline, None, True
    )
    assert output.shape == (6, 9) and np.isfinite(output).all()
    assert calls
    assert meta["balance_smooth_leg_active"][:3, 1].any()
