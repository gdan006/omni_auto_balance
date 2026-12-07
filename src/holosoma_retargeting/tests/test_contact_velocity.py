"""Airborne contacts and discontinuous IK/fallback updates must not pass."""

from dataclasses import replace
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_persistent_anchors as anchors
from holosoma_retargeting.src.balance import source_foot_sides
from holosoma_retargeting.src.balance_contact_transition import CorrectionRelease, confirmed_contacts
from holosoma_retargeting.src.balance_contact_velocity import (
    ContactVelocityConfig,
    ContactVelocityRetargeter,
    correction_rotation_reference,
    height_gated_contacts,
    quaternion_cone,
    urdf_velocity_limits,
)
from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext


def test_stationary_airborne_foot_is_rejected_even_when_xy_schedule_says_contact():
    sides = np.repeat([0, 1], 4)
    feet = np.zeros((8, 8, 3))
    feet[:, 4:, 2] = .173  # User's frame 1457: airborne right sole.
    toes = np.zeros((8, 2, 3))
    toes[:, 1, 2] = .19
    result, _ = height_gated_contacts(np.ones((8, 2), dtype=bool), toes, feet, sides, 30., 0., ContactVelocityConfig())
    assert result[:, 0].all() and not result[:, 1].any()


def test_vertical_motion_and_single_frame_contact_flicker_are_rejected():
    toes = np.zeros((8, 2, 3))
    feet = np.zeros((8, 8, 3))
    source = np.zeros((8, 2), dtype=bool)
    source[2, 0] = True
    source[:, 1] = True
    toes[3, 1, 2] = .04  # Below the height threshold, but moving too fast vertically.
    result, _ = height_gated_contacts(source, toes, feet, np.repeat([0, 1], 4), 30., 0., ContactVelocityConfig())
    assert not result[:, 0].any()
    assert not result[3:5, 1].any()
    assert result[:3, 1].all()


@pytest.mark.parametrize("scale", [.8, 1., 1.4])
def test_quaternion_socp_angle_bound_survives_normalization(scale):
    q = cp.Variable(4)
    target = np.array([np.cos(.12), 0, 0, np.sin(.12)])
    constraints = quaternion_cone(q, np.array([1., 0, 0, 0]), .1) + [q[0] == scale]
    problem = cp.Problem(cp.Minimize(cp.sum_squares(q - target)), constraints)
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == cp.OPTIMAL
    normalized = q.value / np.linalg.norm(q.value)
    assert 2 * np.arccos(abs(normalized[0])) <= .10001


def test_correction_orientation_follows_original_turn_without_quaternion_component_clipping():
    from scipy.spatial.transform import Rotation
    def quat(angle):
        q = Rotation.from_rotvec([0, 0, angle]).as_quat()
        return q[[3, 0, 1, 2]]
    np.testing.assert_allclose(correction_rotation_reference(quat(.3), quat(.1), quat(.2)), quat(.4))


def make_robot(tmp_path):
    bodies, links = [], []
    for side, y in [("left", .09), ("right", -.09)]:
        markers = []
        for i, (x, dy) in enumerate([(-.06, -.03), (-.06, .03), (.06, -.03), (.06, .03)]):
            name = f"{side}_sole_{i}"
            links.append(name)
            markers.append(f'<body name="{name}" pos="{x} {dy} -.695"/>')
        bodies.append(f'<body name="{side}_leg" pos="0 {y} 0">'
                      f'<joint name="{side}_hinge" type="hinge" axis="0 1 0" range="-1 1"/>'
                      '<geom type="sphere" size=".03" mass=".1" pos="0 0 -.3"/>' + "".join(markers) + "</body>")
    xml = tmp_path / "robot.xml"
    xml.write_text('<mujoco><compiler angle="radian"/><worldbody><geom name="ground" type="plane" size="2 2 .1"/>'
                   '<body name="pelvis"><freejoint/><geom type="sphere" size=".05" mass="1"/>'
                   + "".join(bodies) + '</body></worldbody></mujoco>')
    xml.with_suffix('.urdf').write_text('<robot name="toy"><joint name="right_hinge"><limit velocity="1"/></joint>'
                                       '<joint name="left_hinge"><limit velocity="2"/></joint></robot>')
    mapping = {"pelvis": "pelvis", "L_Toe": links[0], "R_Toe": links[4]}
    constants = SimpleNamespace(ROBOT_URDF_FILE=str(xml.with_suffix('.urdf')), OBJECT_NAME="ground", ROBOT_DOF=2,
                                FOOT_STICKING_LINKS=links, DEMO_JOINTS=list(mapping), JOINTS_MAPPING=mapping,
                                MANUAL_LB={}, MANUAL_UB={}, MANUAL_COST={}, NOMINAL_TRACKING_INDICES=[],
                                TOE_NAMES=["L_Toe", "R_Toe"])
    return ContactVelocityRetargeter(constants, None, balance=BalanceConfig(enable=True)), mapping


def test_urdf_velocity_limits_match_names_not_file_order(tmp_path):
    r, _ = make_robot(tmp_path)
    assert r._rate_joint_indices.tolist() == [7, 8]
    assert r._rate_joint_limits.tolist() == [2., 1.]
    path = tmp_path / 'robot.urdf'
    path.write_text('<robot name="empty"/>')
    with pytest.raises(ValueError, match='left_hinge'):
        urdf_velocity_limits(path, r.robot_model)


@pytest.mark.parametrize('flight', [False, True])
def test_real_final_ik_and_inactive_paths_obey_frame_rates(tmp_path, monkeypatch, flight):
    r, mapping = make_robot(tmp_path)
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    baseline = np.tile(q, (7, 1))
    _, feet = r._balance_kinematics.trajectory(baseline)
    paths = np.stack([feet[:, :4, :2].mean(axis=1), feet[:, 4:, :2].mean(axis=1)], axis=1)
    paths[1:3, 1, 0] = .1
    active = np.zeros((7, 2), dtype=bool)
    active[1:3, 1] = True
    monkeypatch.setattr(anchors, "plan_leg_paths", lambda *a: (paths, active, []))
    r._rate_baseline, r._rate_nominal_feet = baseline.copy(), feet.copy()
    r._rate_source_contacts = r._rate_contacts = np.tile([True, False], (7, 1))
    if flight:
        r._rate_contacts[3:] = False
    r._rate_contact_info = dict(source_floor=0., nominal_sole_min_z=np.zeros((7, 2)))
    ground = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, -.5, 0], [.5, .5, 0]])
    points = r._get_robot_link_positions(q, list(mapping.values()))
    contexts = [SourceBalanceContext(np.vstack([points, ground]), source_foot_sides(list(mapping)), ground)] * 7
    output, metadata = r._smooth_leg_pass(
        baseline, dict(qpos_before_balance=baseline.copy()), contexts,
        [{"L_Toe": bool(a), "R_Toe": bool(b)} for a, b in r._rate_contacts], baseline, None, True,
    )
    assert metadata['balance_rate_ok'] and metadata['balance_anchor_ok']
    assert np.max(np.abs(output - baseline)) > .001
    assert np.max(np.abs(np.diff(output[:, 8]))) <= 1 / 30 + 1e-6
    # Independently measured nonlinear FK speed, including the first inactive frame.
    _, actual = r._balance_kinematics.trajectory(output)
    centres = actual[:, 4:].mean(axis=1)
    assert np.max(np.linalg.norm(np.diff(centres, axis=0), axis=1)) <= .75 / 30 + 1e-6
    assert np.max(metadata['balance_rate_residuals']) <= 1e-6
    assert metadata['balance_handoff_active'][3, 1]
    assert np.linalg.norm(metadata['balance_execution_goals_xyz'][3, 1] - feet[3, 4:].mean(axis=0)) > .001


def test_release_keeps_31cm_offset_at_liftoff_and_removes_it_smoothly():
    value = np.array([-.25588, -.17999, -.07])  # Saved old state immediately before frame 977.
    curve = CorrectionRelease.create(977, value, np.zeros(3), 30., 10, .75)
    np.testing.assert_allclose(curve.value(976), value)
    assert np.linalg.norm(curve.value(977)) > .30  # It must not become zero when active flips false.
    points = np.array([curve.value(frame) for frame in range(976, 977 + curve.frames)])
    assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1) * 30) <= .75 + 1e-6
    np.testing.assert_allclose(points[-1], 0., atol=1e-10)


def test_each_foot_needs_its_own_surface_ground_witness():
    sides = np.repeat([0, 1], 4)
    feet = np.zeros((8, 3))
    radii = np.full(8, .005)
    feet[:, 2] = .08
    feet[0, 2] = .005  # Exactly one sphere surface of the LEFT foot touches.
    contact, witnesses = confirmed_contacts(feet, [True, True], sides, 0., radii, .003)
    assert contact.tolist() == [True, False]
    assert witnesses.sum() == 1
    feet[5, 2] = .007  # The right foot now has its own witness, within 2 mm.
    assert confirmed_contacts(feet, [True, True], sides, 0., radii, .003)[0].all()
    feet[5, 2] = -.1  # Deep penetration is not ground contact.
    assert not confirmed_contacts(feet, [True, True], sides, 0., radii, .003)[0][1]


def test_scheduled_touchdown_cannot_latch_or_force_an_airborne_foot(tmp_path, monkeypatch):
    r, mapping = make_robot(tmp_path)
    q = np.array([0., 0, .695, 1, 0, 0, 0, 0, .3])
    baseline = np.tile(q, (5, 1))
    _, feet = r._balance_kinematics.trajectory(baseline)
    r._rate_baseline, r._rate_nominal_feet = baseline.copy(), feet.copy()
    requested = np.tile([True, True], (5, 1))
    requested[0, 1] = False
    r._rate_source_contacts = r._rate_contacts = requested.copy()
    r._rate_contact_info = dict(source_floor=0., nominal_sole_min_z=np.zeros((5, 2)))
    paths = np.stack([feet[:, :4, :2].mean(axis=1), feet[:, 4:, :2].mean(axis=1)], axis=1)
    monkeypatch.setattr(anchors, 'plan_leg_paths', lambda *a: (paths, np.zeros((5, 2), dtype=bool), []))
    ground = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, -.5, 0], [.5, .5, 0]])
    points = r._get_robot_link_positions(q, list(mapping.values()))
    contexts = [SourceBalanceContext(np.vstack([points, ground]), source_foot_sides(list(mapping)), ground)] * 5
    output, metadata = r._smooth_leg_pass(
        baseline, dict(qpos_before_balance=baseline.copy()), contexts,
        [{'L_Toe': bool(a), 'R_Toe': bool(b)} for a, b in requested], baseline, None, True,
    )
    assert np.isfinite(output).all() and metadata['balance_rate_ok']
    assert not metadata['balance_contacts'][1, 1]
    assert metadata['balance_contact_deferred'][1, 1]
    assert metadata['balance_anchor_phase_starts'][1, 1] == -1
    actual = metadata['balance_feet_after']
    confirmed, _ = confirmed_contacts(actual, requested, r._rate_sides, 0., r._balance_kinematics.marker_heights, .003)
    np.testing.assert_array_equal(metadata['balance_contacts'], confirmed)


def test_fast_nominal_frame_initializes_from_current_source_plus_previous_correction(tmp_path, monkeypatch):
    r, _ = make_robot(tmp_path)
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    r._rate_baseline = np.tile(q, (2, 1))
    r._rate_baseline[1, 0] = .1
    previous = q.copy()
    previous[0] = .02
    r._rate_active = True
    captured = []

    def capture(self, **kwargs):
        captured.append(kwargs)
        return kwargs['q_n'], 0.

    monkeypatch.setattr(anchors.PersistentAnchorRetargeter, 'iterate', capture)
    pose, _ = r.iterate(q_n=previous.copy(), q_t_last=previous, frame_idx=1)
    assert pose[0] == pytest.approx(.12)
    np.testing.assert_array_equal(captured[0]['q_t_last'], previous)


def test_rate_gate_also_rejects_same_frame_omni_snap_and_joint_limit_violation(tmp_path):
    r, _ = make_robot(tmp_path)
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    r._rate_baseline = np.tile(q, (2, 1))
    _, r._rate_nominal_feet = r._balance_kinematics.trajectory(r._rate_baseline)
    previous = q.copy()
    previous[0] += .2
    r._rate_active = True
    assert r._additional_pose_violation(q, previous, 1) > 0  # Old inactive/fallback snap is forbidden.
    fast = q.copy()
    fast[8] = .1
    assert r._rate_errors(fast, q, 1)['joint_velocity'] > 0
    # A larger correction allowance must never bypass the URDF absolute-speed cap.
    assert r._additional_pose_violation(fast, q, 1) > 0


@pytest.mark.parametrize('value', [0., -1., np.nan])
def test_invalid_rate_configuration(value):
    with pytest.raises(ValueError):
        replace(ContactVelocityConfig(), joint_correction_speed=value)
