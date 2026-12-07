"""Alternating foot choice, graded points, persistent anchors, and per-frame fallback."""

import json
from types import MethodType, SimpleNamespace

import holosoma_retargeting.src.balance_com_hull_double_support as ds
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance_com_hull import CoMHullConfig


def fixture_motion(count=7, point=(0.32, 0.15, 0.7)):
    rect = np.array([[-0.04, -0.03, 0], [-0.04, 0.03, 0], [0.04, -0.03, 0], [0.04, 0.03, 0]])
    feet = np.tile(np.vstack([rect, rect + [0.4, 0, 0]]), (count, 1, 1))
    feet[:, :, 0] += np.arange(count)[:, None] * 0.001
    poses = feet.reshape(count, -1)

    class Kinematics:
        def forward(self, pose):
            return np.asarray(point), pose.reshape(8, 3).copy()

        def trajectory(self, motion):
            return np.tile(point, (len(motion), 1)), motion.reshape(-1, 8, 3).copy()

    r = SimpleNamespace(
        double_support=ds.DoubleSupportConfig(max_attempts=4),
        com_hull=CoMHullConfig(),
        balance=BalanceConfig(enable=True),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
    )
    calls = []

    def solve(
        self,
        frame,
        seed,
        previous,
        goals,
        hard,
        soft,
        reference,
        contexts,
        contacts,
        locked,
        nominal,
        original,
        moving_side,
    ):
        calls.append((frame, hard.copy(), soft.copy(), goals.copy()))
        for side in (0, 1):
            if hard[side]:
                # The other foot stays at its requested anchor, never released.
                assert not soft[side]
        pose = goals.reshape(-1).copy()
        com, actual = self._balance_kinematics.forward(pose)
        return pose, com, actual

    r._ds_solve_pose = MethodType(solve, r)
    r._ds_propagate = MethodType(ds.CoMHullDoubleSupportRetargeter._ds_propagate, r)
    metadata = dict(
        balance_feet_before=feet.copy(),
        balance_foot_targets=feet.copy(),
        balance_converged=True,
        balance_com_hull_events=np.array([], dtype=str),
    )
    return r, poses, feet, metadata, calls


def run_pass(r, poses, metadata, contacts):
    return ds.CoMHullDoubleSupportRetargeter._refine_double_support(
        r,
        poses.copy(),
        metadata,
        [],
        [{"L_Toe": bool(left), "R_Toe": bool(right)} for left, right in contacts],
        poses,
        None,
        True,
    )


def test_priority_preserves_next_frame_support_and_looks_ahead():
    contacts = np.array([[True, True], [True, False], [True, True]])
    assert ds.preferred_side(contacts, 0) == 1
    contacts = np.ones((8, 2), dtype=bool)
    contacts[3:, 0] = False
    contacts[6:, 1] = False
    assert ds.preferred_side(contacts, 0) == 0


def test_grading_is_foot_to_thigh_and_does_not_move_torso_or_source():
    names = ["L_Toe", "L_Ankle", "L_Knee", "L_Hip", "Pelvis", "R_Toe"]
    sides = np.array([0] * 4 + [1] * 4)
    reference = np.zeros((8, 3))
    goals = reference.copy()
    goals[:4, 0] = 0.1
    offsets = ds.graded_leg_offsets(names, sides, goals, reference, 0, 0.1)
    np.testing.assert_allclose(offsets[:, 0], [0.1, 0.08, 0.035, 0.01, 0, 0])
    np.testing.assert_array_equal(offsets[:, 2], 0)
    np.testing.assert_array_equal(reference, 0)


@pytest.mark.parametrize("mode", ["inside", "single", "flight"])
def test_gate_does_not_run_search_for_inside_single_support_or_flight(monkeypatch, mode):
    r, poses, _, metadata, calls = fixture_motion(point=(0.2, 0, 0.7) if mode == "inside" else (0.2, 0.2, 0.7))
    contacts = np.ones((len(poses), 2), dtype=bool)
    if mode == "single":
        contacts[:, 1] = False
    if mode == "flight":
        contacts[:] = False
    monkeypatch.setattr(ds, "find_foot_shift", lambda *a: pytest.fail("Unexpected foot search"))
    result, meta = run_pass(r, poses, metadata, contacts)
    np.testing.assert_array_equal(result, poses)
    assert not calls
    assert not meta["balance_com_hull_ds_triggered_frames"].any()


def test_foot_choice_alternates_and_reuses_achieved_anchor(monkeypatch):
    r, poses, _, metadata, calls = fixture_motion()
    contacts = np.ones((len(poses), 2), dtype=bool)
    contacts[3:, 1] = False
    monkeypatch.setattr(ds, "find_foot_shift", lambda *a: (np.array([0, 0.01]), []))
    result, meta = run_pass(r, poses, metadata, contacts)
    event = json.loads(meta["balance_com_hull_ds_events"][0])
    assert [attempt["side"] for attempt in event["attempts"]] == [1, 0, 1, 0]
    assert event["accepted"]
    assert event["final_distance"] < event["initial_distance"]
    # On switching feet, the previously moved foot remains at its achieved XY.
    np.testing.assert_allclose(calls[1][3][4:, :2].mean(axis=0), calls[0][3][4:, :2].mean(axis=0))
    assert meta["balance_com_hull_ds_changed_frames"].any()
    assert not np.any(np.max(np.abs(np.diff(result, axis=0)), axis=1) < 1e-10)


def test_failed_future_frames_do_not_erase_successful_current_frame(monkeypatch):
    r, poses, _, metadata, _ = fixture_motion()
    contacts = np.ones((len(poses), 2), dtype=bool)
    contacts[2:, 1] = False
    monkeypatch.setattr(ds, "find_foot_shift", lambda *a: (np.array([0, 0.01]), []))
    solve = r._ds_solve_pose

    def fail_future(*args):
        if args[0] > 0:
            raise RuntimeError("synthetic infeasible")
        return solve(*args)

    r._ds_solve_pose = fail_future
    result, meta = run_pass(r, poses, metadata, contacts)
    assert np.max(np.abs(result[0] - poses[0])) > 0
    np.testing.assert_array_equal(result[1:], poses[1:])
    events = [json.loads(event) for event in meta["balance_com_hull_ds_events"]]
    assert events[0]["accepted"]
    assert events[0]["partial_propagation"]
    assert 1 in events[0]["propagation_failed_frames"]
    assert meta["balance_com_hull_ds_changed_frames"][0]
    assert meta["balance_com_hull_ds_fallback_frames"][1:].all()
    assert not np.any(np.max(np.abs(np.diff(result, axis=0)), axis=1) < 1e-10)


@pytest.mark.parametrize("already_accepted", [False, True])
def test_frame_806_failure_keeps_799_to_805_and_continues_807(already_accepted):
    r, poses, feet, _, _ = fixture_motion(count=810)
    contacts = np.ones((810, 2), dtype=bool)
    phases = ds.contact_phases(contacts)
    ids = np.zeros((810, 2), dtype=int)
    ids[:, 1] = 1
    moved = feet[799].copy()
    moved[4:, 1] += 0.10
    fallback = poses.copy()
    # The source motion for propagation is deliberately different at 806.
    source = poses.copy()
    source[806, 0] += 0.02
    preserved = np.zeros(810, dtype=bool)
    preserved[806] = already_accepted
    solve = r._ds_solve_pose

    def fail_one_frame(*args):
        if args[0] == 806:
            raise RuntimeError("CVXPY solve failed: infeasible")
        return solve(*args)

    r._ds_solve_pose = fail_one_frame
    failures, successes = [], []
    result, _, _ = r._ds_propagate(
        source,
        feet,
        799,
        moved.reshape(-1),
        moved,
        feet,
        [],
        contacts,
        source,
        None,
        True,
        phases,
        ids,
        fallback_motion=fallback,
        accepted_frames=preserved,
        failures=failures,
        successful_frames=successes,
    )
    np.testing.assert_array_equal(result[:799], source[:799])
    np.testing.assert_allclose(result[799], moved.reshape(-1))
    assert np.max(np.abs(result[805] - fallback[805])) > 0.01
    np.testing.assert_array_equal(result[806], source[806] if already_accepted else fallback[806])
    assert np.max(np.abs(result[807] - fallback[807])) > 0.01
    assert successes == [799, 800, 801, 802, 803, 804, 805, 807, 808, 809]
    assert failures[0]["frame"] == 806
    assert failures[0]["fallback"] == ("previously_accepted_pose" if already_accepted else "original_omni")


def test_cumulative_shift_is_bounded_per_phase_not_per_attempt(monkeypatch):
    r, poses, original_feet, metadata, _ = fixture_motion(count=1, point=(0.2, 2, 0.7))
    r.double_support = ds.DoubleSupportConfig(max_attempts=10)
    monkeypatch.setattr(ds, "find_foot_shift", lambda *a: (np.array([0, 0.3]), []))
    result, meta = run_pass(r, poses, metadata, np.ones((1, 2), dtype=bool))
    actual = result.reshape(1, 8, 3)
    for side in (0, 1):
        shift = (actual[0, side * 4 : (side + 1) * 4, :2] - original_feet[0, side * 4 : (side + 1) * 4, :2]).mean(
            axis=0
        )
        assert np.linalg.norm(shift) <= 0.30 + 1e-9
    assert len(json.loads(meta["balance_com_hull_ds_events"][0])["attempts"]) <= 10
    assert not meta["balance_com_hull_ds_converged"]


def test_anchor_persists_until_liftoff_then_releases_before_next_contact():
    r, poses, feet, _, _ = fixture_motion(count=9)
    contacts = np.ones((9, 2), dtype=bool)
    contacts[4:7, 1] = False
    phases = ds.contact_phases(contacts)
    ids = np.full((9, 2), -1, dtype=int)
    for index, (side, start, stop) in enumerate(phases):
        ids[start : stop + 1, side] = index
    moved = feet[1].copy()
    moved[4:, 1] += 0.10
    result, goals, end = r._ds_propagate(
        poses,
        feet,
        1,
        moved.reshape(-1),
        moved,
        feet,
        [],
        contacts,
        poses,
        None,
        True,
        phases,
        ids,
    )
    assert end == 8  # The unchanged left stance must also keep its anchor to liftoff.
    actual = result.reshape(9, 8, 3)
    for frame in (2, 3):
        np.testing.assert_allclose(actual[frame, 4:, :2].mean(axis=0), moved[4:, :2].mean(axis=0))
    np.testing.assert_allclose(actual[4, 4:, 1].mean() - feet[4, 4:, 1].mean(), 0.10 * 2 / 3)
    np.testing.assert_allclose(actual[6, 4:], feet[6, 4:])
    np.testing.assert_array_equal(actual[7, 4:], feet[7, 4:])
    np.testing.assert_allclose(actual[8, :4].mean(axis=0), feet[1, :4].mean(axis=0))


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        ds.DoubleSupportConfig(max_attempts=11)
    with pytest.raises(ValueError):
        ds.DoubleSupportConfig(thigh_weight=0.5)


@pytest.mark.parametrize("outside", [False, True])
def test_actual_omni_then_double_support_pipeline(tmp_path, monkeypatch, outside):
    links, bodies = [], []
    for side, y in (("left", 0.09), ("right", -0.09)):
        for index, (x, dy) in enumerate(((-0.06, -0.03), (-0.06, 0.03), (0.06, -0.03), (0.06, 0.03))):
            name = f"{side}_sole_{index}"
            links.append(name)
            bodies.append(f'<body name="{name}" pos="{x} {y + dy} -.695"/>')
    xml = tmp_path / "robot.xml"
    xml.write_text(
        '<mujoco><worldbody><geom name="ground" type="plane" size="2 2 .1"/>'
        '<body name="pelvis"><freejoint/>'
        f'<geom name="torso" type="sphere" size=".05" mass="1" pos="0 {0.2 if outside else 0} 0"/>'
        + "".join(bodies)
        + "</body></worldbody></mujoco>"
    )
    mapping = {"pelvis": "pelvis", "L_Toe": links[0], "R_Toe": links[4]}
    constants = SimpleNamespace(
        ROBOT_URDF_FILE=str(xml.with_suffix(".urdf")),
        OBJECT_NAME="ground",
        ROBOT_DOF=0,
        FOOT_STICKING_LINKS=links,
        DEMO_JOINTS=list(mapping),
        JOINTS_MAPPING=mapping,
        MANUAL_LB={},
        MANUAL_UB={},
        MANUAL_COST={},
        NOMINAL_TRACKING_INDICES=[],
    )
    r = ds.CoMHullDoubleSupportRetargeter(
        constants,
        None,
        balance=BalanceConfig(enable=True),
        double_support=ds.DoubleSupportConfig(max_attempts=2),
    )
    calls = []
    iterate = r.iterate

    def record(**kwargs):
        target = kwargs.get("balance_target")
        calls.append((kwargs["frame_idx"], target))
        if target is not None and target.soft_xy_sides.any():
            assert target.contacts.sum() == 1  # One foot released in XY, one anchored.
            assert target.landing_z_sides.any()  # Released foot still stays on its plane.
        return iterate(**kwargs)

    monkeypatch.setattr(r, "iterate", record)
    q = np.array([0, 0, 0.7, 1, 0, 0, 0])
    human = np.tile([[0, 0, 0.7], [-0.06, 0.06, 0.005], [-0.06, -0.12, 0.005]], (6, 1, 1))
    objects = np.tile([0, 0, 0, 1, 0, 0, 0], (6, 1))
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    destination = tmp_path / "result.npz"
    output, *_ = r.retarget_motion(
        human,
        objects,
        objects,
        ground,
        ground,
        [{"L_Toe": True, "R_Toe": True}] * 6,
        q_a_init=q,
        dest_res_path=str(destination),
    )
    assert [(frame, target is None) for frame, target in calls[:6]] == [(i, True) for i in range(6)]
    assert np.isfinite(output).all()
    with np.load(destination, allow_pickle=False) as saved:
        np.testing.assert_allclose(saved["qpos"], output)
        events = [json.loads(event) for event in saved["balance_com_hull_ds_events"]]
        if outside:
            assert events
            assert any(target is not None for _, target in calls[6:])
            assert not saved["balance_com_hull_ds_converged"]
        else:
            assert not events
            assert len(calls) == 6
