"""Geometry, touchdown gating, and atomic acceptance of the separate offline pass."""

import json
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance_com_hull import (
    CoMHullConfig,
    CoMHullRetargeter,
    find_foot_shift,
    hull_residual,
    touchdown_events,
)


def soles():
    rectangle = np.array([[-0.04, -0.03, 0], [-0.04, 0.03, 0], [0.04, -0.03, 0], [0.04, 0.03, 0]])
    return rectangle, rectangle + [0.4, 0, 0]


def test_already_inside_needs_no_shift_or_solver_iterations():
    stance, landing = soles()
    shift, history = find_foot_shift(np.array([0.2, 0, 0.7]), stance, landing, CoMHullConfig())
    np.testing.assert_array_equal(shift, [0, 0])
    assert history == []


def test_shift_reduces_true_hull_distance_within_bound():
    stance, landing = soles()
    point = np.array([0.32, 0.12, 0.7])
    cfg = CoMHullConfig()
    before = np.linalg.norm(hull_residual(point, stance, landing, np.zeros(2)))
    shift, history = find_foot_shift(point, stance, landing, cfg)
    after = np.linalg.norm(hull_residual(point, stance, landing, shift))
    assert after < before / 10
    assert np.linalg.norm(shift) <= cfg.max_shift + 1e-6
    assert len(history) <= 10


def test_unreachable_point_not_claimed_contained():
    stance, landing = soles()
    point = np.array([0.3, 2, 0.7])
    shift, _ = find_foot_shift(point, stance, landing, CoMHullConfig(max_shift=0.05))
    assert np.linalg.norm(shift) <= 0.05 + 1e-6
    assert np.linalg.norm(hull_residual(point, stance, landing, shift)) > 1


def test_touchdown_gate_skips_initial_contact_and_flight_landings():
    contacts = np.array([[True, False], [True, False], [True, True], [False, False], [True, True]])
    assert touchdown_events(contacts) == [(2, 1, 0)]


@pytest.mark.parametrize("fail", [False, True])
def test_postpass_accepts_improvement_or_rolls_back_whole_event_without_freezing(fail):
    stance, landing = soles()
    feet = np.tile(np.vstack([stance, landing]), (16, 1, 1))
    # Ordinary motion is changing throughout; a rejected event must preserve it.
    feet[:, :, 0] += np.arange(16)[:, None] * 0.001
    poses = feet.reshape(16, -1)
    contacts = np.ones((16, 2), dtype=bool)
    contacts[:10, 1] = False

    class Kinematics:
        def trajectory(self, motion):
            return np.tile([0.32, 0.12, 0.7], (len(motion), 1)), motion.reshape(-1, 8, 3).copy()

    def execute(
        self,
        motion,
        contexts,
        contact_flags,
        locked,
        nominal,
        original,
        touchdown,
        side,
        begin,
        stance_end,
        end,
        shift,
        phase_ids,
        anchors,
    ):
        trial = motion.copy()
        points = trial.reshape(-1, 8, 3)
        points[begin : end + 1, 4:, :2] += shift
        if fail:
            # Mutating the private candidate before failure must not leak out.
            raise RuntimeError("IK frame 10: infeasible")
        return trial, anchors, {frame: points[frame].copy() for frame in range(begin, end + 1)}

    r = SimpleNamespace(
        com_hull=CoMHullConfig(),
        balance=BalanceConfig(enable=True),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _balance_kinematics=Kinematics(),
    )
    r._execute_event = MethodType(execute, r)
    result, metadata = CoMHullRetargeter._refine_balance(
        r,
        poses.copy(),
        [],
        [{"L_Toe": bool(a), "R_Toe": bool(b)} for a, b in contacts],
        poses,
        None,
        True,
    )
    event = json.loads(metadata["balance_com_hull_events"][0])
    if fail:
        np.testing.assert_array_equal(result, poses)
        assert not event["accepted"]
        assert "IK frame 10" in event["reason"]
        assert not metadata["balance_com_hull_changed_frames"].any()
    else:
        assert event["accepted"]
        assert event["actual_distance"] < event["baseline_actual_distance"]
        assert metadata["balance_com_hull_changed_frames"].any()
    assert not np.any(np.max(np.abs(np.diff(result, axis=0)), axis=1) < 1e-10)


def test_nonfinite_parameters_rejected():
    with pytest.raises(ValueError):
        CoMHullConfig(max_shift=float("nan"))


@pytest.mark.parametrize("outside", [False, True])
def test_actual_omni_pipeline_runs_nominal_pass_before_scan(tmp_path, monkeypatch, outside):
    links, bodies = [], []
    for side, y in (("left", 0.09), ("right", -0.09)):
        for i, (dx, dy) in enumerate(((-0.06, -0.03), (-0.06, 0.03), (0.06, -0.03), (0.06, 0.03))):
            name = f"{side}_sole_{i}"
            links.append(name)
            bodies.append(f'<body name="{name}" pos="{dx} {y + dy} -0.695"/>')
    xml = tmp_path / "robot.xml"
    xml.write_text(
        '<mujoco><worldbody><geom name="ground" type="plane" size="2 2 0.1"/>'
        '<body name="pelvis"><freejoint/>'
        f'<geom name="torso" type="sphere" size="0.05" mass="1" pos="0 {0.2 if outside else 0} 0"/>'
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
    r = CoMHullRetargeter(constants, None, balance=BalanceConfig(enable=True))
    calls = []
    original_iterate = r.iterate

    def record(**kwargs):
        calls.append((kwargs["frame_idx"], kwargs.get("balance_target") is not None))
        return original_iterate(**kwargs)

    monkeypatch.setattr(r, "iterate", record)
    q = np.array([0, 0, 0.7, 1, 0, 0, 0])
    human = np.tile([[0, 0, 0.7], [-0.06, 0.06, 0.005], [-0.06, -0.12, 0.005]], (6, 1, 1))
    objects = np.tile([0, 0, 0, 1, 0, 0, 0], (6, 1))
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    destination = tmp_path / "result.npz"
    result, *_ = r.retarget_motion(
        human,
        objects,
        objects,
        ground,
        ground,
        [{"L_Toe": True, "R_Toe": i >= 2} for i in range(6)],
        q_a_init=q,
        dest_res_path=str(destination),
    )
    assert calls[:6] == [(i, False) for i in range(6)]
    with np.load(destination, allow_pickle=False) as saved:
        assert saved["balance_frame_flow"] == "nominal_omni_then_touchdown_com_hull_scan"
        np.testing.assert_allclose(saved["qpos"], result)
        event = json.loads(saved["balance_com_hull_events"][0])
        if outside:
            assert any(target for _, target in calls[6:])
            # This rigid model can tilt slightly within the sole-height tolerance,
            # but cannot reach the geometric foot plan. Do not certify containment.
            assert not saved["balance_converged"]
            if event["accepted"]:
                assert event["reason"] == "improved_not_contained"
                assert event["actual_distance"] < event["baseline_actual_distance"]
            else:
                np.testing.assert_allclose(result, saved["qpos_before_balance"])
        else:
            assert event["reason"] == "already_inside"
            assert len(calls) == 6
