"""Forward-first rays, area-based direction selection and shared foot-search budget."""

import json
from dataclasses import replace

import holosoma_retargeting.src.balance_com_hull_forward_center as fc
import numpy as np
import pytest
from test_com_hull_double_support import fixture_motion


def sample_feet():
    rect = np.array([[-.04, -.03, 0], [-.04, .03, 0], [.04, -.03, 0], [.04, .03, 0]])
    return rect, rect + [.4, .2, 0]


def test_fan_tries_forward_then_the_area_expanding_side_of_each_angle():
    stance, moving = sample_feet()
    fan = fc.area_expanding_directions([1, 0], stance, moving, (15, 30, 45), .05)
    assert [r["angle_deg"] for r in fan] == [0, 15, 30, 45, -15, -30, -45]
    for preferred, opposite in zip(fan[1:4], fan[4:], strict=True):
        assert preferred["probe_area"] >= opposite["probe_area"]
        assert preferred["direction"][0] > 0 and opposite["direction"][0] > 0
        assert np.linalg.norm(preferred["direction"]) == pytest.approx(1)


def test_direction_selection_rotates_with_motion():
    stance, moving = sample_feet()
    angle = .73
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated_stance, rotated_moving = stance.copy(), moving.copy()
    rotated_stance[:, :2] = stance[:, :2] @ rotation.T
    rotated_moving[:, :2] = moving[:, :2] @ rotation.T
    before = fc.area_expanding_directions([1, 0], stance, moving, (15, 30, 45), .05)
    after = fc.area_expanding_directions(rotation @ [1, 0], rotated_stance, rotated_moving, (15, 30, 45), .05)
    assert [r["angle_deg"] for r in before] == [r["angle_deg"] for r in after]
    np.testing.assert_allclose([r["probe_area"] for r in before], [r["probe_area"] for r in after])


def setup(monkeypatch, point=(.32, .15, .7)):
    r, poses, _, metadata, calls = fixture_motion(count=2, point=point)
    r.forward_center = fc.ForwardCenterConfig()
    # The fixture is a SimpleNamespace, so supply current planner hooks that
    # normal ForwardCenterRetargeter instances obtain through their class.
    r._planning_metrics = lambda *args: fc.center_metrics(*args)
    r._planning_shift = lambda *args: fc.find_forward_shift(*args)
    r._planning_area_proposal_allowed = lambda: True
    r.double_support = replace(r.double_support, max_attempts=10)
    contacts = np.array([[True, True], [True, False]])
    monkeypatch.setattr(fc, "forward_direction", lambda *args, **kw: (np.array([1., 0]), "test_com_velocity"))
    return r, poses, metadata, contacts, calls


def run(r, poses, metadata, contacts):
    return fc.ForwardCenterRetargeter._refine_double_support(
        r, poses.copy(), metadata, [],
        [{"L_Toe": bool(left), "R_Toe": bool(right)} for left, right in contacts],
        poses, None, True,
    )


def test_lateral_com_can_improve_after_forward_only_geometry_fails(monkeypatch):
    r, poses, metadata, contacts, calls = setup(monkeypatch)
    result, meta = run(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert event["attempts"][0]["angle_deg"] == event["attempts"][1]["angle_deg"] == 0
    assert any(a["accepted"] and abs(a["angle_deg"]) > 0 for a in event["attempts"])
    assert event["accepted"] and event["final"]["distance"] < event["initial"]["distance"]
    assert len(event["attempts"]) <= 10 and not np.array_equal(result[0], poses[0])
    assert all(hard.sum() == 1 for _, hard, _, _ in calls if hard.any())


def test_ik_failure_switches_angle_without_inheriting_the_forward_cap(monkeypatch):
    r, poses, metadata, contacts, _ = setup(monkeypatch, point=(.5, .1, .7))
    solve = r._ds_solve_pose
    monkeypatch.setattr(fc, "find_forward_shift", lambda p, s, m, d, maximum, *args: (
        min(.06, maximum) * d, dict(max_advance=maximum)
    ))

    def fail_straight(*args):
        side, goals, seed = args[-1], args[3], args[1].reshape(8, 3)
        mask = np.arange(8) // 4 == side
        delta = (goals[mask] - seed[mask]).mean(axis=0)
        if abs(delta[1]) < 1e-9:
            raise RuntimeError("straight IK infeasible")
        # The other foot stays at its actual anchor.
        np.testing.assert_allclose(goals[~mask], seed[~mask])
        return solve(*args)

    r._ds_solve_pose = fail_straight
    _, meta = run(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    attempts = event["attempts"]
    assert attempts[0]["reason"] == attempts[1]["reason"] == "straight IK infeasible"
    assert abs(attempts[2]["angle_deg"]) == 15
    assert attempts[2]["geometry"]["max_advance"] == pytest.approx(attempts[0]["geometry"]["max_advance"])
    assert any(a["accepted"] for a in attempts)


def test_all_failed_rays_share_ten_attempts_and_leave_motion_intact(monkeypatch):
    r, poses, metadata, contacts, _ = setup(monkeypatch)
    count = []
    monkeypatch.setattr(fc, "find_forward_shift", lambda p, s, m, d, maximum, *args: (
        .01 * d, dict(max_advance=maximum)
    ))

    def fail(*args):
        count.append(args[0])
        raise RuntimeError("IK infeasible")

    r._ds_solve_pose = fail
    result, meta = run(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert len(event["attempts"]) == len(count) == 10 and count == [0] * 10
    assert {abs(a["angle_deg"]) for a in event["attempts"]} == {0, 15, 30, 45}
    assert [a["side"] for a in event["attempts"]] == [1, 0] * 5
    assert not event["accepted"]
    np.testing.assert_array_equal(result, poses)


def test_successful_forward_step_does_not_run_angled_candidates(monkeypatch):
    r, poses, metadata, contacts, _ = setup(monkeypatch, point=(.5, 0, .7))
    _, meta = run(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert event["accepted"] and event["final"]["distance"] <= r.com_hull.containment_tolerance
    assert all(a["angle_deg"] == 0 for a in event["attempts"])


def test_area_does_not_override_worse_fk_containment(monkeypatch):
    r, poses, metadata, contacts, _ = setup(monkeypatch)
    solve = r._ds_solve_pose

    def bad_fk(*args):
        q, _, feet = solve(*args)
        return q, np.array([10, 10, .7]), feet

    r._ds_solve_pose = bad_fk
    result, meta = run(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert not event["accepted"] and any(a.get("reason") == "post-IK containment became worse" for a in event["attempts"])
    np.testing.assert_array_equal(result, poses)


@pytest.mark.parametrize("angles", [(), (0, 15), (15, 90), (30, 15), (15, 15), (float("nan"),)])
def test_bad_angle_configuration_is_rejected(angles):
    with pytest.raises(ValueError):
        fc.ForwardCenterConfig(fallback_angles_deg=angles)
