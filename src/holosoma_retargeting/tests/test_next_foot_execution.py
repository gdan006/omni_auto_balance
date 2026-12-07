"""Accepted foot plans must execute even after the XCoM search gate closes."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_socp
from holosoma_retargeting.src.balance import BalanceSchedule


def foot_clip():
    sides = np.array([0] * 4 + [1] * 4)
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (6, 1, 1))
    contacts = np.ones((6, 2), dtype=bool)
    contacts[:3, 1] = False
    return feet, contacts, sides


def test_candidate_only_moves_next_foot_not_current_stance():
    feet, contacts, sides = foot_clip()
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig())
    shifts = np.zeros((len(schedule.phases), 2))
    actual = feet[1].copy()
    actual[sides == 0] += [0.01, 0.005, 0]
    index = schedule.phase_ids[3, 1]
    zero, coefficient = schedule.candidate_template(1, index, shifts, schedule.foot_targets(shifts), actual)
    for delta in ([0.02, 0.01], [-0.01, 0.02]):
        candidate = zero.copy()
        candidate[:, sides == 1, :2] += coefficient[:, None, None] * np.asarray(delta)
        np.testing.assert_allclose(candidate[1:, sides == 0], np.tile(actual[sides == 0], (5, 1, 1)))
        np.testing.assert_allclose(candidate[3, sides == 1, :2], feet[3, sides == 1, :2] + delta)
    with pytest.raises(ValueError, match="already touched down"):
        schedule.candidate_template(1, schedule.phase_ids[1, 0], shifts, schedule.foot_targets(shifts), actual)


def test_plan_executes_after_gate_closes_and_through_touchdown(monkeypatch):
    feet, contacts, sides = foot_clip()
    motion = feet.reshape(6, -1).copy()
    original = motion.copy()
    calls, searches = [], []

    class Kinematics:
        marker_heights = np.zeros(8)

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, poses):
            return np.tile([0, 0, 0.7], (len(poses), 1)), poses.reshape(-1, 8, 3).copy()

    def iterate(**kwargs):
        frame = kwargs["frame_idx"]
        # Past/current/future nominal poses remain untouched while solving.
        np.testing.assert_array_equal(motion, original)
        target = kwargs["balance_target"]
        calls.append((frame, target.track_xy_sides))
        return target.feet.reshape(-1).copy(), 0.0

    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True, placement_optimizer="socp", touchdown_ik_timing="continuous", touchdown_predictor="vhip"
        ),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
        iterate=iterate,
        w_nominal_tracking_init=1.0,
        nominal_tracking_tau=10.0,
    )
    gates = iter([0.1, 0, 0, 0, 0, 0])
    monkeypatch.setattr(balance_ipop, "xcom_distance", lambda *_: next(gates))
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))

    def search(evaluate, initial, cfg, **kwargs):
        searches.append(kwargs["frame"])
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        other = np.arange(6) != kwargs["frame"]
        np.testing.assert_array_equal(candidate.payload["motion"][other], original[other])
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    monkeypatch.setattr(balance_socp, "search_socp", search)
    contexts = [SimpleNamespace(target=lambda _: (None, None, None)) for _ in motion]
    result, metadata = balance_ipop.refine_ipop(r, motion.copy(), contexts, contacts, original, None, True)
    assert searches == [0]  # Gate closed on every subsequent frame.
    assert [frame for frame, _ in calls] == [0, 1, 2, 3, 4, 5]
    assert metadata["balance_plan_execution_frames"].tolist() == [False, True, True, True, True, True]
    assert not metadata["balance_plan_execution_failed"].any()
    np.testing.assert_allclose(result.reshape(6, 8, 3)[3:, sides == 1, 0], feet[3:, sides == 1, 0] + 0.02)
    np.testing.assert_array_equal(result.reshape(6, 8, 3)[:, sides == 0], feet[:, sides == 0])
    np.testing.assert_array_equal(result[0], original[0])


def test_trial_gate_search_ik_commit_order_and_previous_committed_pose(monkeypatch):
    """A trial must not become the robot state before balance/plan execution."""
    feet, contacts, sides = foot_clip()
    preview = feet.reshape(6, -1).copy()
    events, committed = [], []

    class Kinematics:
        marker_heights = np.zeros(8)

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

    def omni(frame, previous):
        assert len(committed) == frame
        if frame:
            np.testing.assert_array_equal(previous, committed[-1])
        events.append((frame, "omni_trial"))
        return preview[frame].copy()

    gate_frames = iter(range(6))

    def gate(*_):
        frame = next(gate_frames)
        assert len(committed) == frame
        events.append((frame, "gate"))
        return 0.1 if frame == 0 else 0.0

    def ik(**kwargs):
        frame = kwargs["frame_idx"]
        assert len(committed) == frame
        if frame:
            np.testing.assert_array_equal(kwargs["q_t_last"], committed[-1])
        events.append((frame, "foot_ik"))
        return kwargs["balance_target"].feet.reshape(-1).copy(), 0.0

    def search(evaluate, initial, cfg, **kwargs):
        frame = kwargs["frame"]
        events.append((frame, "search"))
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    def commit(frame, pose):
        assert len(committed) == frame
        events.append((frame, "commit"))
        committed.append(pose.copy())

    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True, placement_optimizer="socp", touchdown_ik_timing="continuous", touchdown_predictor="vhip"
        ),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
        iterate=ik,
        w_nominal_tracking_init=1.0,
        nominal_tracking_tau=10.0,
    )
    monkeypatch.setattr(balance_ipop, "xcom_distance", gate)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))
    monkeypatch.setattr(balance_socp, "search_socp", search)
    contexts = [SimpleNamespace(target=lambda _: (None, None, None)) for _ in preview]
    result, metadata = balance_ipop.refine_ipop(
        r, preview, contexts, contacts, preview, None, True, nominal_frame=omni, on_commit=commit
    )
    assert events[:5] == [(0, "omni_trial"), (0, "gate"), (0, "search"), (0, "foot_ik"), (0, "commit")]
    for frame in range(1, 6):
        assert [stage for t, stage in events if t == frame] == ["omni_trial", "gate", "foot_ik", "commit"]
    np.testing.assert_array_equal(result, committed)
    np.testing.assert_array_equal(metadata["qpos_before_balance"], preview)
    np.testing.assert_allclose(result.reshape(6, 8, 3)[3:, sides == 1, 0], 0.02 + feet[3:, sides == 1, 0])
    assert metadata["balance_frame_flow"] == "source_omni_trial_gate_socp_foot_ik_commit"
