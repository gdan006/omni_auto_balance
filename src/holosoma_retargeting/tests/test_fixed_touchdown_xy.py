"""Achieved touchdown XY is immutable; leg angles and yaw remain free."""
import numpy as np
import pytest
import test_contact_velocity as helpers

from holosoma_retargeting.src.balance import BalanceTarget
from holosoma_retargeting.src.balance_fixed_touchdown_xy import FixedTouchdownXYRetargeter, audit_touchdown_anchors
from holosoma_retargeting.src.balance_persistent_anchors import anchored_pose_violation
from holosoma_retargeting.src.touchdown_anchor import TouchdownAnchors, TOUCHDOWN_XY_FK_PRECISION


def rectangle():
    rect = np.array([[-.04, -.03, .005], [-.04, .03, .005], [.04, -.03, .005], [.04, .03, .005]])
    return np.vstack([rect, rect + [.3, 0, 0]]), np.repeat([0, 1], 4)


def test_capture_achieved_pose_once_never_follow_later_ik_or_ground_flicker():
    state = TouchdownAnchors()
    actual, _ = rectangle()
    actual[:4, :2] += [.123, .234]
    expected = actual[:4].copy()
    state.arm_swing(0, False, True)
    state.observe(0, 10, actual[:4], True, True)
    actual[:] = 99.  # No array alias into the accepted pose.
    state.observe(0, 11, actual[:4], True, True)
    state.observe(0, 12, actual[:4], True, False)
    np.testing.assert_array_equal(state.points[0], expected)
    assert state.starts[0] == 10
    state.release_lifted([True, False])
    np.testing.assert_array_equal(state.points[0], expected)
    state.release_lifted([False, False])
    assert not state.points and not state.starts
    state.arm_swing(0, False, True)
    state.observe(0, 20, actual[:4], True, True)
    assert state.starts[0] == 20
    np.testing.assert_array_equal(state.points[0], actual[:4])


def test_scheduled_airborne_foot_cannot_latch():
    state = TouchdownAnchors()
    actual, _ = rectangle()
    state.observe(0, 1, actual[:4], True, False)
    state.observe(1, 1, actual[4:], False, True)
    assert not state.points


def test_yaw_is_free_and_xy_acceptance_is_one_mm():
    feet, sides = rectangle()
    target = BalanceTarget(None, feet.copy(), np.array([True, False]), fixed_stance_center=True,
                           relative_stance=True, stance_center_xy_only=True, exact_stance_center_xy=True)
    rotated = feet.copy()
    angle = .25
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated[:4, :2] = feet[:4, :2] @ rot.T
    rotated[4:, 0] += .2  # Swing foot remains free.
    assert anchored_pose_violation(rotated, feet, sides, target, .001, .001) == 0
    shifted = rotated.copy()
    shifted[:4, 0] += .0005
    assert anchored_pose_violation(shifted, feet, sides, target, .001, .001) == 0
    shifted[:4, 0] += .00055
    assert anchored_pose_violation(shifted, feet, sides, target, .001, .001) > 0
    target.exact_stance_center_xy = False
    assert anchored_pose_violation(shifted, feet, sides, target, .001, .001) == 0


@pytest.mark.parametrize('flight', [False, True])
def test_real_socp_executor_holds_xy_without_freezing_robot(tmp_path, monkeypatch, flight):
    original_factory = helpers.make_robot
    def factory(path):
        old, mapping = original_factory(path)
        r = FixedTouchdownXYRetargeter(old.task_constants, None, balance=old.balance)
        original_pass = r._smooth_leg_pass
        def final_pass(*a, **kw):
            r._rate_contact_info['source_horizontal_speed'] = np.zeros((7, 2))
            output, meta = original_pass(*a, **kw)
            assert meta['balance_anchor_policy'] == 'corrected_touchdown_xy_until_scheduled_liftoff'
            assert meta['balance_touchdown_xy_max_error'] <= TOUCHDOWN_XY_FK_PRECISION
            # IK is recomputed for moving body/swing leg, not q[t] = q[t-1].
            assert np.max(np.abs(np.diff(output, axis=0))) > 1e-5
            if flight:
                assert np.all(meta['balance_anchor_phase_starts'][3:] == -1)
            return output, meta
        r._smooth_leg_pass = final_pass
        return r, mapping
    monkeypatch.setattr(helpers, 'make_robot', factory)
    helpers.test_real_final_ik_and_inactive_paths_obey_frame_rates(tmp_path, monkeypatch, flight)


def test_final_audit_accepts_sub_mm_error_but_rejects_excess_and_rebasing():
    feet, sides = rectangle()
    actual = np.tile(feet, (3, 1, 1))
    anchors = np.tile(np.stack([feet[:4].mean(0), feet[4:].mean(0)]), (3, 1, 1))
    meta = dict(balance_feet_after=actual, balance_foot_sides=sides, balance_anchor_positions=anchors,
                balance_anchor_phase_starts=np.tile([0, -1], (3, 1)),
                balance_touchdown_xy_hard_sides=np.tile([True, False], (3, 1)),
                balance_touchdown_xy_latched=np.tile([False, False], (3, 1)))
    assert audit_touchdown_anchors(meta)['balance_touchdown_xy_max_error'] == 0
    actual[1, :4, 0] += .0005
    assert audit_touchdown_anchors(meta)['balance_touchdown_xy_max_error'] < .001
    actual[1, :4, 0] += .0006
    with pytest.raises(ValueError, match='Planted foot moved'):
        audit_touchdown_anchors(meta)
    actual[1, :4, 0] -= .0011
    anchors[1, 0, 0] += .0001
    with pytest.raises(ValueError, match='anchor changed'):
        audit_touchdown_anchors(meta)


def test_initial_stance_and_uncorrected_touchdown_do_not_get_new_exact_anchor():
    state = TouchdownAnchors()
    feet, _ = rectangle()
    state.observe(0, 0, feet[:4], True, True)
    state.observe(0, 1, feet[:4], True, True)
    state.arm_swing(1, False, False)
    state.observe(1, 20, feet[4:], True, True)
    assert not state.points
    state.arm_swing(1, False, True)
    state.observe(1, 21, feet[4:], True, False)
    assert not state.points
    state.observe(1, 22, feet[4:], True, True)
    assert set(state.points) == {1}


def test_exact_xy_validation_is_scoped_per_foot():
    feet, sides = rectangle()
    target = BalanceTarget(None, feet.copy(), np.array([True, True]), fixed_stance_center=True,
                           relative_stance=True, stance_center_xy_only=True, exact_stance_center_xy=True,
                           exact_stance_center_sides=np.array([False, True]))
    shifted = feet.copy()
    shifted[:4, 0] += .0005  # Legacy stance keeps its existing window.
    assert anchored_pose_violation(shifted, feet, sides, target, .001, .001) == 0
    shifted[4:, 0] += .00105  # Corrected touchdown must remain within 1 mm.
    assert anchored_pose_violation(shifted, feet, sides, target, .001, .001) > 0


def test_real_ik_only_corrected_landing_receives_exact_anchor(tmp_path, monkeypatch):
    from holosoma_retargeting.src import balance_persistent_anchors as anchors
    from holosoma_retargeting.src.balance import source_foot_sides
    from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext

    old, mapping = helpers.make_robot(tmp_path)
    r = FixedTouchdownXYRetargeter(old.task_constants, None, balance=old.balance)
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    baseline = np.tile(q, (8, 1))
    _, feet = r._balance_kinematics.trajectory(baseline)
    paths = np.stack([feet[:, :4, :2].mean(axis=1), feet[:, 4:, :2].mean(axis=1)], axis=1)
    paths[1:4, 1, 0] += .005
    active = np.zeros((8, 2), dtype=bool)
    active[1:4, 1] = True
    monkeypatch.setattr(anchors, 'plan_leg_paths', lambda *a: (paths, active, []))
    requested = np.tile([True, True], (8, 1))
    requested[1:3, 1] = False
    r._rate_baseline, r._rate_nominal_feet = baseline.copy(), feet.copy()
    r._rate_source_contacts = r._rate_contacts = requested.copy()
    r._rate_contact_info = dict(source_floor=0., nominal_sole_min_z=np.zeros((8, 2)),
                                source_horizontal_speed=np.zeros((8, 2)))
    ground = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, -.5, 0], [.5, .5, 0]])
    points = r._get_robot_link_positions(q, list(mapping.values()))
    contexts = [SourceBalanceContext(np.vstack([points, ground]), source_foot_sides(list(mapping)), ground)] * 8
    output, meta = r._smooth_leg_pass(
        baseline, dict(qpos_before_balance=baseline.copy()), contexts,
        [{'L_Toe': bool(a), 'R_Toe': bool(b)} for a, b in requested], baseline, None, True)
    assert not meta['balance_touchdown_xy_hard_sides'][:, 0].any()
    assert not meta['balance_touchdown_xy_hard_sides'][:4].any()
    assert meta['balance_touchdown_xy_latched'][3, 1]
    assert meta['balance_touchdown_xy_hard_sides'][4:, 1].all()
    assert meta['balance_touchdown_xy_max_error'] <= TOUCHDOWN_XY_FK_PRECISION
    assert np.max(np.abs(output[:, 8])) > 1e-4
