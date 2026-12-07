"""Tests for the agreed per-frame XCoM -> safe-region projection -> next-foot -> IK/ZMP check flow."""

import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig, RetargeterConfig
from holosoma_retargeting.src.balance import (
    GRAVITY,
    BalancePlanner,
    BalanceSchedule,
    RobotBalanceKinematics,
    balance_converged,
    balance_errors,
    capture_point_at_touchdown,
    contact_mask,
    motion_states,
    outside_support,
    project_support,
    shifted_source_vertices,
    sole_polygon,
    source_foot_sides,
)
from scipy.spatial.transform import Rotation


def standing_clip(count=12):
    sole = np.array([[-0.06, -0.03, 0], [-0.06, 0.03, 0], [0.06, -0.03, 0], [0.06, 0.03, 0]])
    feet = np.tile(np.vstack([sole + [0, 0.09, 0], sole + [0, -0.09, 0]]), (count, 1, 1))
    return feet, np.ones((count, 2), dtype=bool), np.repeat([0, 1], 4), np.tile([0.0, 0.0, 0.7], (count, 1))


def stepping_clip():
    feet, contacts, sides, com = standing_clip()
    contacts[:4, 1] = False
    feet[:, sides == 1, 0] += (0.1 * np.minimum(np.arange(len(feet)) / 4, 1))[:, None]
    com[:, 0] = 0.3 * np.arange(len(com)) / 30
    com[:, 1] = 0.09
    return feet, contacts, sides, com


def candidate_data():
    feet, contacts, sides, com = stepping_clip()
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    planner = BalancePlanner(schedule, cfg)
    shifts = np.zeros((len(schedule.phases), 2))
    targets = schedule.foot_targets(shifts)
    velocity, _, zmp = motion_states(com, 1 / cfg.fps, com[:, 2])
    return cfg, schedule, planner, shifts, targets, com, velocity, zmp, feet


def test_balance_is_opt_in():
    assert not RetargeterConfig().balance.enable


def test_relative_contact_diagnostics_use_previous_frame_and_original_tolerance():
    feet, contacts, sides, com = standing_clip()
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet.copy(), contacts, sides, cfg)
    targets = feet.copy()
    feet[:, :, 0] += np.arange(len(feet))[:, None] * 0.002
    errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(feet) - 1, relative_stance_tolerance=0.003)
    assert errors["contact_error"] == pytest.approx(0.002)
    assert balance_converged(errors, cfg)
    feet[5, 0, 0] += 0.02
    errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(feet) - 1, relative_stance_tolerance=0.003)
    assert errors["contact_error"] > 0.003
    assert not balance_converged(errors, cfg)


def test_fixed_center_diagnostics_allow_yaw_but_reject_accumulated_drift():
    feet, contacts, sides, com = standing_clip()
    cfg = BalanceConfig()
    targets = feet.copy()
    schedule = BalanceSchedule(targets, contacts, sides, cfg)
    for k in range(len(feet)):
        theta = np.deg2rad(k * 3)
        rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        for side in (0, 1):
            centre = targets[k, sides == side, :2].mean(axis=0)
            feet[k, sides == side, :2] = (feet[k, sides == side, :2] - centre) @ rotation + centre
    errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(feet) - 1, fixed_stance_center=True)
    assert errors["contact_error"] < 1e-12
    assert balance_converged(errors, cfg)
    feet[:, :, 0] += np.arange(len(feet))[:, None] * 0.0005
    errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(feet) - 1, fixed_stance_center=True)
    assert errors["contact_error"] == pytest.approx(0.0055)
    assert not balance_converged(errors, cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 0},
        {"horizon_frames": 2},
        {"max_iterations": 0},
        {"support_margin": -1},
        {"support_margin": float("nan")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError, match="balance"):
        BalanceConfig(**kwargs)


def test_capture_prediction_accounts_for_remaining_time():
    xi, u = np.array([0.1, -0.03]), np.array([0.02, 0.0])
    np.testing.assert_allclose(capture_point_at_touchdown(xi, u, 0, 0.7), xi)
    predicted = capture_point_at_touchdown(xi, u, 0.3, 0.7)
    assert np.linalg.norm(predicted - u) > np.linalg.norm(xi - u)


def test_exact_safe_region_inset_and_euclidean_corner_projection():
    rectangle = np.array([[-0.1, -0.05], [0.1, -0.05], [0.1, 0.05], [-0.1, 0.05]])
    safe = sole_polygon(rectangle, 0.005)
    np.testing.assert_allclose(safe.min(axis=0), [-0.095, -0.045])
    np.testing.assert_allclose(safe.max(axis=0), [0.095, 0.045])
    point = np.array([0.125, 0.085])
    np.testing.assert_allclose(project_support(point, safe), [0.095, 0.045])
    assert outside_support(point, safe) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="empty sole"):
        sole_polygon(rectangle, 0.06)


def test_current_safe_region_insets_combined_hull_once():
    feet, contacts, sides, _ = standing_clip()
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig())
    safe = schedule.actual_support(0, feet[0])
    expected = sole_polygon(feet[0], schedule.cfg.support_margin)
    np.testing.assert_allclose(safe, expected)


def test_inside_support_does_not_change_a_foot():
    feet, contacts, sides, com = standing_clip()
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    planner = BalancePlanner(schedule, cfg)
    shifts = np.zeros((len(schedule.phases), 2))
    velocity, _, zmp = motion_states(com, 1 / cfg.fps, com[:, 2])
    assert planner.propose(0, com, velocity, zmp, feet[0], shifts, schedule.foot_targets(shifts)) is None


def test_only_next_touchdown_is_adjusted_and_inputs_remain_unchanged():
    cfg, schedule, planner, shifts, targets, com, velocity, zmp, feet = candidate_data()
    saved = [value.copy() for value in (com, velocity, shifts, targets)]
    update = planner.propose(0, com, velocity, zmp, feet[0], shifts, targets)
    assert update is not None
    assert update.touchdown == 4
    assert schedule.phases[update.phase_index].side == 1
    phase = schedule.phases[update.phase_index]
    projection = project_support(update.predicted_xcom, phase.polygon)
    np.testing.assert_allclose(update.touchdown_projection, projection)
    np.testing.assert_allclose(update.ideal_shift, update.predicted_xcom - projection)
    np.testing.assert_allclose(update.ideal_position, phase.points[:, :2].mean(axis=0) + update.ideal_shift)
    assert outside_support(update.predicted_xcom, phase.polygon + update.ideal_shift) < 1e-10
    assert np.linalg.norm(update.shift) <= cfg.max_step_adjustment + 1e-7
    np.testing.assert_array_equal(update.targets[:, schedule.sides == 0], targets[:, schedule.sides == 0])
    np.testing.assert_array_equal(update.targets[:, :, 2], targets[:, :, 2])
    for before, after in zip(saved, (com, velocity, shifts, targets)):
        np.testing.assert_array_equal(before, after)


def test_replanning_does_not_modify_past_or_move_current_swing_pose():
    _, schedule, planner, shifts, _, com, velocity, zmp, _ = candidate_data()
    phase_index = schedule.phase_ids[4, 1]
    shifts[phase_index] = [0.03, 0.0]
    targets = schedule.foot_targets(shifts)
    actual = targets[1].copy()
    update = planner.propose(1, com, velocity, zmp, actual, shifts, targets)
    assert update is not None
    np.testing.assert_array_equal(update.targets[:1], targets[:1])
    np.testing.assert_allclose(update.targets[1, schedule.sides == 1], actual[schedule.sides == 1])


def test_feasible_ideal_shift_is_not_pulled_back_to_preserve_the_original_step():
    _, old_schedule, _, shifts, targets, com, velocity, zmp, feet = candidate_data()
    cfg = BalanceConfig(max_step_adjustment=0.5, max_swing_speed=10)
    schedule = BalanceSchedule(feet, old_schedule.contacts, old_schedule.sides, cfg)
    update = BalancePlanner(schedule, cfg).propose(0, com, velocity, zmp, feet[0], shifts, targets)
    assert np.linalg.norm(update.ideal_shift) > 0.1
    np.testing.assert_allclose(update.shift, update.ideal_shift, atol=2e-6)


def test_pending_touchdown_is_recomputed_even_when_current_xcom_is_inside():
    _, schedule, planner, shifts, targets, com, velocity, zmp, feet = candidate_data()
    velocity = np.zeros_like(velocity)
    assert planner.propose(0, com, velocity, zmp, feet[0], shifts, targets) is None
    pending = int(schedule.phase_ids[4, 1])
    update = planner.propose(0, com, velocity, zmp, feet[0], shifts, targets, pending_phase=pending)
    assert update.phase_index == pending
    np.testing.assert_allclose(update.current_error, 0)


def test_absolute_replanning_does_not_add_the_previous_shift_again():
    _, _, planner, shifts, targets, com, velocity, zmp, feet = candidate_data()
    first = planner.propose(0, com, velocity, zmp, feet[0], shifts, targets)
    shifts[first.phase_index] = first.shift
    second = planner.propose(0, com, velocity, zmp, feet[0], shifts, first.targets)
    np.testing.assert_allclose(second.shift, first.shift, atol=1e-7)
    np.testing.assert_allclose(second.targets, first.targets, atol=1e-7)


def test_no_future_step_is_reported_instead_of_changing_initial_state():
    feet, contacts, sides, com = standing_clip()
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    planner = BalancePlanner(schedule, cfg)
    velocity = np.tile([0.3, 0, 0], (len(com), 1))
    with pytest.raises(RuntimeError, match="no future touchdown"):
        planner.propose(
            0,
            com,
            velocity,
            com[:, :2],
            feet[0],
            np.zeros((len(schedule.phases), 2)),
            schedule.base_feet,
        )


def test_infeasible_placement_does_not_relax_reach_or_velocity():
    _, schedule, _, shifts, targets, com, velocity, zmp, feet = candidate_data()
    cfg = BalanceConfig(max_leg_reach_xy=0.001)
    with pytest.raises(RuntimeError, match="constraints infeasible"):
        BalancePlanner(schedule, cfg).propose(0, com, velocity, zmp, feet[0], shifts, targets)


def test_nominal_swing_orientation_is_preserved_instead_of_smoothed():
    feet, contacts, sides, _ = stepping_clip()
    markers = sides == 1
    center = feet[2, markers].mean(axis=0)
    feet[2, markers] = (feet[2, markers] - center) @ Rotation.from_euler("z", np.pi).as_matrix().T + center
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig())
    np.testing.assert_array_equal(schedule.base_feet[2, markers], feet[2, markers])


def test_nominal_swing_spike_remains_a_constraint_violation():
    cfg, schedule, _, shifts, targets, com, velocity, zmp, feet = candidate_data()
    schedule.base_feet[2, schedule.sides == 1, 0] += 0.3
    with pytest.raises(RuntimeError, match="constraints infeasible"):
        BalancePlanner(schedule, cfg).propose(0, com, velocity, zmp, feet[0], shifts, targets)


def test_nominal_foot_tilt_and_z_are_never_projected():
    feet, contacts, sides, _ = standing_clip()
    points = feet[0, sides == 0]
    center = points.mean(axis=0)
    tilted = (points - center) @ Rotation.from_euler("x", 0.5).as_matrix().T + center + [0, 0, 0.02]
    feet[:, sides == 0] = tilted
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig())
    phase = schedule.phases[schedule.phase_ids[0, 0]]
    np.testing.assert_array_equal(phase.points, tilted)
    np.testing.assert_array_equal(schedule.base_feet[:, sides == 0], feet[:, sides == 0])


def test_first_frame_contact_is_repaired_without_changing_input_schedule():
    feet, contacts, sides, _ = standing_clip()
    contacts[0] = False
    feet[0, :, 0] += 0.01
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig())
    assert schedule.contacts[0].all()
    assert not contacts[0].any()


def test_missing_interior_contacts_and_airborne_first_frame_are_rejected():
    feet, contacts, sides, _ = standing_clip()
    contacts[3] = False
    with pytest.raises(ValueError, match=r"\[3\]"):
        BalanceSchedule(feet, contacts, sides, BalanceConfig())
    contacts[:] = True
    contacts[0] = False
    feet[0, :, 2] = 0.1
    with pytest.raises(ValueError, match=r"\[0\]"):
        BalanceSchedule(feet, contacts, sides, BalanceConfig())


def test_opt_in_flight_schedule_preserves_contacts_and_has_no_fake_hull():
    feet, contacts, sides, _ = standing_clip()
    contacts[3:5] = False
    original = contacts.copy()
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig(), allow_flight=True)
    np.testing.assert_array_equal(schedule.contacts, original)
    np.testing.assert_array_equal(contacts, original)
    assert not schedule.supported[3:5].any()
    assert (schedule.phase_ids[3:5] == -1).all()
    assert schedule.actual_support(3, feet[3]).shape == (0, 2)
    assert schedule.support_vertices(3, np.zeros((len(schedule.phases), 2))).shape == (0, 2)
    assert schedule.supported[5]


def test_flight_vhip_diagnostics_are_nan_without_clamping_supported_frames():
    _, _, _, com = standing_clip()
    com[4:7, 2] += [0.2, 0.4, 0.2]
    from scipy.signal import savgol_filter  # noqa: PLC0415

    supported = 9.81 + savgol_filter(com, 5, 3, deriv=2, delta=1 / 30, axis=0)[:, 2] > 0
    assert supported.any() and not supported.all()
    with pytest.raises(ValueError, match="no clamping"):
        motion_states(com, 1 / 30, com[:, 2], model="vhip")
    _, xi, zmp = motion_states(com, 1 / 30, com[:, 2], model="vhip", support_mask=supported)
    assert np.isnan(xi[~supported]).all() and np.isnan(zmp[~supported]).all()
    assert np.isfinite(xi[supported]).all() and np.isfinite(zmp[supported]).all()
    feet, contacts, sides, com = standing_clip()
    contacts[3:5] = False
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig(), allow_flight=True)
    # balance_errors must never request a hull on those flight frames.
    actual_support = schedule.actual_support

    def guarded_hull(frame, points):
        assert schedule.supported[frame]
        return actual_support(frame, points)

    schedule.actual_support = guarded_hull
    errors = balance_errors(com, feet, feet, schedule, BalanceConfig(), 0, len(feet) - 1)
    assert balance_converged(errors, BalanceConfig())


def test_caller_contact_names_must_cover_both_sides():
    with pytest.raises(ValueError, match="left and one right"):
        contact_mask([{"left_toe": True, "left_heel": True}])


def test_reconstructed_zmp_is_checked_not_assumed_feasible():
    feet, contacts, sides, com = standing_clip()
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    targets = schedule.foot_targets(np.zeros((len(schedule.phases), 2)))
    assert balance_converged(balance_errors(com, feet, targets, schedule, cfg, 0, len(com) - 1), cfg)
    com[3, 0] += 0.02
    errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(com) - 1)
    assert errors["zmp_violation"] > cfg.zmp_tolerance
    assert not balance_converged(errors, cfg)


def test_future_foot_does_not_support_zmp_before_touchdown():
    feet, contacts, sides, com = stepping_clip()
    com[:, :2] = [0.1, -0.09]
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    targets = schedule.foot_targets(np.zeros((len(schedule.phases), 2)))
    before = balance_errors(com, feet, targets, schedule, cfg, 0, 3)
    after = balance_errors(com, feet, targets, schedule, cfg, 4, len(com) - 1)
    assert before["zmp_violation"] > 0.1
    assert after["zmp_violation"] < 1e-10


def test_touchdown_capture_checks_region_membership_instead_of_centroid_offset():
    feet, contacts, sides, com = stepping_clip()
    com[:, :2] = [0.14, -0.09]  # Inside the new sole, 4 cm away from its centroid.
    cfg = BalanceConfig()
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    targets = schedule.foot_targets(np.zeros((len(schedule.phases), 2)))
    phase_index = int(schedule.phase_ids[4, 1])
    errors = balance_errors(com, feet, targets, schedule, cfg, 4, len(com) - 1, phase_index=phase_index)
    assert errors["capture_error"] < 1e-10
    com[:, 0] = 0.18
    errors = balance_errors(com, feet, targets, schedule, cfg, 4, len(com) - 1, phase_index=phase_index)
    assert errors["capture_error"] == pytest.approx(0.025)


def test_varying_nominal_height_is_measured_not_reconstructed():
    _, _, _, com = standing_clip()
    com[:, 2] += np.linspace(0, 0.2, len(com))
    original = com.copy()
    velocity, xi, _ = motion_states(com, 1 / 30, com[:, 2])
    np.testing.assert_array_equal(com, original)
    np.testing.assert_allclose(xi, com[:, :2] + velocity[:, :2] / np.sqrt(GRAVITY / com[:, 2])[:, None])


def test_com_jacobian_rotated_root_and_independent_object_mass():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body name="robot"><freejoint/>
        <geom type="sphere" size="0.1" pos="0.12 0.03 0.05" mass="2"/>
        <body name="left_marker" pos="0 0.1 -0.5"/>
        <body name="right_marker" pos="0 -0.1 -0.5"/>
      </body>
      <body name="object" pos="5 0 0"><freejoint/>
        <geom type="sphere" size="0.1" mass="200"/>
      </body>
    </worldbody></mujoco>
    """)
    kin = RobotBalanceKinematics(model, ["left_marker", "right_marker"])
    q = model.qpos0.copy()
    q[:3] = [0, 0, 0.7]
    q[3:7] = np.array([0.8, 0.2, -0.3, 0.4]) / np.linalg.norm([0.8, 0.2, -0.3, 0.4])
    indices = np.arange(7)
    com, jac = kin.com_jacobian(q, indices)
    assert com[0] < 1  # Independent 200 kg object must not enter robot CoM.
    numeric = np.zeros_like(jac)
    for col in indices:
        plus, minus = q.copy(), q.copy()
        plus[col] += 1e-6
        minus[col] -= 1e-6
        mujoco.mj_normalizeQuat(model, plus)
        mujoco.mj_normalizeQuat(model, minus)
        numeric[:, col] = (kin.forward(plus)[0] - kin.forward(minus)[0]) / 2e-6
    np.testing.assert_allclose(jac, numeric, atol=2e-7)


def test_motion_states_units_and_directions():
    dt, height = 1 / 30, 0.7
    times = np.arange(9) * dt
    com = np.column_stack([0.3 * times, -0.2 * times, np.full(9, height)])
    velocity, xi, zmp = motion_states(com, dt, height)
    np.testing.assert_allclose(velocity[:, :2], np.tile([0.3, -0.2], (9, 1)), atol=1e-12)
    np.testing.assert_allclose(xi, com[:, :2] + velocity[:, :2] / np.sqrt(GRAVITY / height))
    np.testing.assert_allclose(zmp, com[:, :2], atol=1e-12)


def test_source_edit_translates_both_ankle_and_toe_but_preserves_other_points():
    names = ["Pelvis", "L_Knee", "L_Ankle", "L_Toe", "R_Ankle", "R_Toe"]
    labels = source_foot_sides(names)
    vertices = np.arange(24, dtype=float).reshape(8, 3) / 100
    original = vertices.copy()
    offsets = np.array([[0.03, -0.02], [-0.01, 0.04]])
    edited = shifted_source_vertices(vertices, labels, offsets)
    np.testing.assert_allclose(edited[[2, 3], :2], vertices[[2, 3], :2] + offsets[0])
    np.testing.assert_allclose(edited[[4, 5], :2], vertices[[4, 5], :2] + offsets[1])
    np.testing.assert_array_equal(edited[[0, 1, 6, 7]], original[[0, 1, 6, 7]])
    np.testing.assert_array_equal(edited[:, 2], original[:, 2])
    np.testing.assert_array_equal(vertices, original)


def test_trigger_threshold_is_independent_of_touchdown_acceptance_tolerance():
    _, old_schedule, _, shifts, targets, com, velocity, zmp, feet = candidate_data()
    cfg = BalanceConfig(xcom_trigger_threshold=0.001, xcom_tolerance=0.5)
    schedule = BalanceSchedule(feet, old_schedule.contacts, old_schedule.sides, cfg)
    update = BalancePlanner(schedule, cfg).propose(0, com, velocity, zmp, feet[0], shifts, targets)
    assert update is not None  # Small trigger still works with loose acceptance tolerance.
    assert balance_converged(
        {
            "capture_error": 0.02,
            "zmp_violation": 0,
            "contact_error": 0,
            "swing_speed_violation": 0,
        },
        cfg,
    )  # The trigger does not tighten acceptance.
