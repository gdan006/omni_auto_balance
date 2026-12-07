"""20 mm height variant must preserve Omni XY flags and distinguish hull from IK anchors."""

import numpy as np
import pytest
import test_contact_velocity as old_tests
from holosoma_retargeting.src.balance_omni_height import (
    OmniHeightConfig,
    OmniHeightRetargeter,
    height_limited_contacts,
)
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


def test_extra_penetration_fk_gate_removed_but_other_checks_remain(tmp_path, monkeypatch):
    old, _ = old_tests.make_robot(tmp_path)
    r = OmniHeightRetargeter(old.task_constants, None, balance=old.balance)
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    monkeypatch.setattr(r, '_update_jacobians_and_phis_from_q', lambda _: ({}, {(0, 1): -.0010010577244}))
    monkeypatch.setattr(r, '_compute_self_collision_constraints', lambda _: ({}, {}))
    assert InteractionMeshRetargeter._configuration_kinematic_violation(r, q, 805) > 1e-6
    assert r._configuration_kinematic_violation(q, 805) == 0
    assert r.penetration_tolerance == .001  # Omni's solver inequality is unchanged.
    assert r._last_fk_non_penetration_excess == pytest.approx(1.0577244e-6)
    q[7] = 1.01
    assert r._configuration_kinematic_violation(q, 805) > .009
    q[0] = np.nan
    assert np.isinf(r._configuration_kinematic_violation(q, 805))


def test_height_uses_lowest_surface_including_radius_and_ground_offset():
    sides = np.repeat([0, 1], 4)
    feet = np.zeros((4, 8, 3))
    feet[..., 2] = .2 + .005 + .1
    feet[:, 0, 2] = .2 + .005 + np.array([.019, .020, .020001, .015])
    feet[:, 4, 2] = .2 + .005 + .015
    source = np.ones((4, 2), dtype=bool)
    source[3, 1] = False
    result = height_limited_contacts(feet, source, sides, np.full(8, .005), .2, .020)
    np.testing.assert_array_equal(result[:, 0], [True, True, False, True])
    np.testing.assert_array_equal(result[:, 1], [True, True, True, False])
    assert source[0, 0]  # Function does not mutate schedule.


def test_planning_and_current_fk_share_twenty_mm_threshold(tmp_path):
    old, _ = old_tests.make_robot(tmp_path)
    r = OmniHeightRetargeter(old.task_constants, None, balance=old.balance)
    feet = np.zeros((4, 8, 3))
    radii = r._balance_kinematics.marker_heights
    feet[..., 2] = radii + .015
    feet[2:, 4:, 2] += .010  # 25 mm: reject R even if source is stationary.
    toes = np.zeros((4, 2, 3))
    source = np.ones((4, 2), bool)
    source[0] = False
    contacts, _ = r._estimate_contacts(source, toes, feet, r._rate_sides, 30., 0., r.contact_velocity)
    for frame in range(4):
        np.testing.assert_array_equal(contacts[frame], r._current_support_contacts(feet[frame], source[frame]))
    assert contacts[1].all() and contacts[2:].tolist() == [[True, False], [True, False]]
    # 15 mm is sufficient for hull, but must not turn into a physical anchor.
    r._rate_active = True
    q = np.array([0., 0, .710, 1, 0, 0, 0, 0, 0])
    r._rate_baseline = np.tile(q, (2, 1))
    _, r._rate_nominal_feet = r._balance_kinematics.trajectory(r._rate_baseline)
    r._execution_hard = np.array([True, False])
    assert np.isinf(r._additional_pose_violation(q, q, 1))


@pytest.mark.parametrize('value', [0., -.01, np.nan])
def test_invalid_height(value):
    with pytest.raises(ValueError):
        OmniHeightConfig(value)


@pytest.mark.parametrize('flight', [False, True])
def test_real_height_variant_ik_and_handoff(tmp_path, monkeypatch, flight):
    old_factory = old_tests.make_robot

    def factory(path):
        old, mapping = old_factory(path)
        r = OmniHeightRetargeter(old.task_constants, None, balance=old.balance)
        run = r._smooth_leg_pass

        def run_pass(*args, **kwargs):
            r._rate_contact_info['source_horizontal_speed'] = np.zeros((7, 2))
            output, metadata = run(*args, **kwargs)
            assert metadata['balance_hull_contact_mode'] == 'omni_source_height'
            expected = r._height_contacts(metadata['balance_feet_after'], r._rate_source_contacts)
            np.testing.assert_array_equal(metadata['balance_hull_contacts'], expected)
            return output, metadata

        r._smooth_leg_pass = run_pass
        return r, mapping

    monkeypatch.setattr(old_tests, 'make_robot', factory)
    old_tests.test_real_final_ik_and_inactive_paths_obey_frame_rates(tmp_path, monkeypatch, flight)
