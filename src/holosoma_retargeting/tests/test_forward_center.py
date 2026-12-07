"""One-sided search, polygon-area centroid, centering gate and per-frame fallback."""

import json

import holosoma_retargeting.src.balance_com_hull_forward_center as fc
import numpy as np
import pytest
from test_com_hull_double_support import fixture_motion


def centered_soles():
    rect = np.array([[-0.04, -0.03, 0], [-0.04, 0.03, 0], [0.04, -0.03, 0], [0.04, 0.03, 0]])
    return rect + [-0.2, 0, 0], rect + [0.2, 0, 0]


def test_true_area_centroid_not_mean_of_vertices():
    polygon = np.array([[0, 0], [4, 0], [1, 2], [0, 2]])
    np.testing.assert_allclose(fc.polygon_centroid(polygon), [1.4, 0.8])
    np.testing.assert_allclose(fc.polygon_centroid(polygon[::-1] + [5, -3]), [6.4, -2.2])
    assert not np.allclose(fc.polygon_centroid(polygon), polygon.mean(axis=0))


def test_forward_direction_uses_nominal_com_velocity():
    com = np.column_stack([np.arange(6) * 0.1, np.zeros(6), np.ones(6) * 0.7])
    feet = np.vstack(centered_soles())
    direction, source = fc.forward_direction(com, 3, feet, 30, fc.ForwardCenterConfig())
    np.testing.assert_allclose(direction, [1, 0])
    assert source == "nominal_com_velocity"


def test_low_speed_fallback_has_defined_direction_without_world_axis_guess():
    feet = np.vstack(centered_soles())
    com = np.tile([0, 0.1, 0.7], (4, 1))
    direction, source = fc.forward_direction(com, 1, feet, 30, fc.ForwardCenterConfig())
    np.testing.assert_allclose(direction, [0, 1], atol=1e-10)
    assert source == "stationary_center_to_com"
    direction, _ = fc.forward_direction(com, 1, feet, 30, fc.ForwardCenterConfig(), current_com=np.array([0.1, 0, 0.7]))
    np.testing.assert_allclose(direction, [1, 0], atol=1e-10)


def test_ray_allowance_respects_cumulative_phase_disk():
    origin = np.zeros(2)
    position = np.array([0.1, 0.2])
    direction = np.array([1, 0])
    upper = fc.ray_allowance(position, origin, direction, 0.6)
    np.testing.assert_allclose(np.linalg.norm(position + upper * direction), 0.6)
    assert upper >= 0


def test_larger_forward_domain_centers_com_more_than_old_range():
    stance, moving = centered_soles()
    point = np.array([0.25, 0, 0.7])
    direction = np.array([1, 0])
    cfg = fc.ForwardCenterConfig(center_weight=1.0)
    short, _ = fc.find_forward_shift(point, stance, moving, direction, 0.3, cfg)
    expanded, record = fc.find_forward_shift(point, stance, moving, direction, 0.6, cfg)
    short_feet, expanded_feet = moving.copy(), moving.copy()
    short_feet[:, :2] += short
    expanded_feet[:, :2] += expanded
    short_error = fc.center_metrics(point, np.vstack([stance, short_feet]), cfg)["center_error"]
    expanded_error = fc.center_metrics(point, np.vstack([stance, expanded_feet]), cfg)["center_error"]
    assert expanded_error < short_error / 5
    assert expanded[0] > 0.3 and expanded[0] <= 0.6
    assert expanded[1] == 0
    assert record["advance"] >= 0


def test_search_does_not_move_backwards_when_forward_makes_center_worse():
    stance, moving = centered_soles()
    shift, _ = fc.find_forward_shift(
        np.array([-0.2, 0, 0.7]), stance, moving, np.array([1, 0]), 0.6, fc.ForwardCenterConfig()
    )
    np.testing.assert_array_equal(shift, [0, 0])


def setup_pass(count=2):
    r, poses, feet, metadata, calls = fixture_motion(count=count, point=(0.2, 0, 0.7))
    # The inherited mock starts soles at 0 and .4. Centre them at -.2 and .2.
    poses = poses.copy()
    poses.reshape(count, 8, 3)[:, :, 0] -= 0.2
    metadata["balance_feet_before"] = poses.reshape(count, 8, 3).copy()
    metadata["balance_foot_targets"] = metadata["balance_feet_before"].copy()
    r.forward_center = fc.ForwardCenterConfig(center_weight=1.0, angular_fallback=False)
    contacts = np.ones((count, 2), dtype=bool)
    contacts[1:, 1] = False  # Right is not the next support foot, so it gets priority.
    return r, poses, metadata, contacts, calls


def run_pass(r, poses, metadata, contacts):
    return fc.ForwardCenterRetargeter._refine_double_support(
        r,
        poses.copy(),
        metadata,
        [],
        [{"L_Toe": bool(left), "R_Toe": bool(right)} for left, right in contacts],
        poses,
        None,
        True,
    )


def test_inside_hull_near_edge_still_triggers_centering_and_uses_expanded_foot_range():
    r, poses, metadata, contacts, calls = setup_pass()
    result, meta = run_pass(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert event["initial"]["distance"] == 0
    assert event["initial"]["center_error"] > 0.15
    assert event["priority_side"] == 1
    assert event["accepted"]
    assert event["final"]["center_error"] <= 0.02
    assert event["attempts"][0]["shift"][0] > 0.3
    assert abs(event["attempts"][0]["shift"][1]) < 1e-10
    assert meta["balance_com_hull_ds_triggered_frames"][0]
    assert calls
    assert not np.array_equal(result[0], poses[0])


def test_airborne_foot_cannot_create_current_double_support_hull():
    r, poses, metadata, contacts, calls = setup_pass()
    r._current_support_contacts = lambda feet, scheduled: np.array([True, False]) & scheduled
    result, meta = run_pass(r, poses, metadata, contacts)
    event = json.loads(meta['balance_com_hull_ds_events'][0])
    assert event['reason'] == 'no_ground_witness_for_current_hull'
    assert not calls and not meta['balance_com_hull_ds_triggered_frames'].any()
    assert not np.isfinite(meta['balance_com_hull_ds_distances']).any()
    np.testing.assert_array_equal(result, poses)


def test_fallback_frame_does_not_erase_earlier_centering():
    r, poses, metadata, contacts, _ = setup_pass(count=4)
    contacts[:] = True
    solve = r._ds_solve_pose

    def fail_future(*args):
        if args[0] > 0:
            raise RuntimeError("synthetic IK infeasible")
        return solve(*args)

    r._ds_solve_pose = fail_future
    result, meta = run_pass(r, poses, metadata, contacts)
    assert not np.array_equal(result[0], poses[0])
    np.testing.assert_array_equal(result[1:], poses[1:])
    assert meta["balance_com_hull_ds_fallback_frames"][1:].all()


def test_ik_failure_halves_the_next_forward_interval_for_that_foot():
    r, poses, metadata, contacts, _ = setup_pass()
    r._ds_solve_pose = lambda *args: (_ for _ in ()).throw(RuntimeError("IK failed"))
    _, meta = run_pass(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    attempts = event["attempts"]
    assert [attempt["side"] for attempt in attempts] == [1, 0, 1, 0]
    assert attempts[2]["geometry"]["max_advance"] < attempts[0]["geometry"]["max_advance"]


def test_actual_com_outside_hull_is_rejected_even_if_center_error_is_smaller():
    r, poses, metadata, contacts, _ = setup_pass()
    solve = r._ds_solve_pose

    def invalid_containment(*args):
        pose, _, feet = solve(*args)
        center = fc.polygon_centroid(fc.sole_polygon(feet, 0))
        return pose, np.r_[center + [0, 0.04], 0.7], feet

    r._ds_solve_pose = invalid_containment
    result, meta = run_pass(r, poses, metadata, contacts)
    np.testing.assert_array_equal(result, poses)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert not event["accepted"]
    assert any(attempt.get("reason") == "post-IK containment became worse" for attempt in event["attempts"])


def test_nonfinite_or_negative_configuration_is_rejected():
    with pytest.raises(ValueError):
        fc.ForwardCenterConfig(preferred_max_shift=float("nan"))
    with pytest.raises(ValueError):
        fc.ForwardCenterConfig(center_weight=-1)


def test_default_no_longer_centers_com_already_inside_hull():
    r, poses, metadata, contacts, calls = setup_pass()
    r.forward_center = fc.ForwardCenterConfig()
    result, meta = run_pass(r, poses, metadata, contacts)
    np.testing.assert_array_equal(result, poses)
    assert not calls
    assert not meta["balance_com_hull_ds_triggered_frames"].any()
    assert meta["balance_com_hull_ds_center_weight"] == 0
    assert meta["balance_com_hull_ds_converged"]


def test_default_search_still_moves_only_forward_to_reduce_outside_distance():
    stance, moving = centered_soles()
    point = np.array([0.35, 0, 0.7])
    cfg = fc.ForwardCenterConfig()
    before = fc.center_metrics(point, np.vstack([stance, moving]), cfg)["distance"]
    shift, _ = fc.find_forward_shift(point, stance, moving, np.array([1, 0]), 0.6, cfg)
    moved = moving.copy()
    moved[:, :2] += shift
    after = fc.center_metrics(point, np.vstack([stance, moved]), cfg)["distance"]
    assert 0 < shift[0] <= 0.6 and shift[1] == 0
    assert after < before / 10
