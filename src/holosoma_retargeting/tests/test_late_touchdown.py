"""Late swing search must never move the robot before touchdown-1."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_late_touchdown, balance_socp
from holosoma_retargeting.src.balance import BalanceSchedule


def clip():
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (20, 1, 1))
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    sides = np.array([0] * 4 + [1] * 4)
    return feet, contacts, sides


def test_default_window_and_late_template_preserve_ordinary_swing_and_stance():
    feet, contacts, sides = clip()
    cfg = BalanceConfig()
    assert cfg.touchdown_ik_timing == "pre_touchdown"
    assert cfg.touchdown_search_window_frames == 10
    schedule = BalanceSchedule(feet, contacts, sides, cfg)
    assert [t for t in range(20) if balance_late_touchdown.search_window(schedule, t, 10)] == list(range(6, 16))
    phase = schedule.phase_ids[16, 1]
    targets = schedule.foot_targets(np.zeros((len(schedule.phases), 2)))
    actual = feet[6].copy()
    actual[sides == 0, 0] += 0.01
    zero, coef = balance_late_touchdown.candidate_template(schedule, 6, phase, targets, feet, actual)
    candidate = zero.copy()
    candidate[:, sides == 1, :2] += coef[:, None, None] * np.array([0.02, 0])
    np.testing.assert_array_equal(candidate[6:15, sides == 1], feet[6:15, sides == 1])
    np.testing.assert_allclose(candidate[15:, sides == 1, 0], feet[15:, sides == 1, 0] + 0.02)
    np.testing.assert_array_equal(candidate[6:, sides == 0], np.tile(actual[sides == 0], (14, 1, 1)))
    planned = np.ones(len(schedule.phases), dtype=bool)
    assert not balance_late_touchdown.execution_sides(schedule, planned, 14)[1]
    assert balance_late_touchdown.execution_sides(schedule, planned, 15)[1]
    assert balance_late_touchdown.execution_sides(schedule, planned, 16)[1]
    assert balance_late_touchdown.search_window(schedule, 16, 10) is None
    shorter = contacts.copy()
    shorter[:8, 1] = True
    shortened_schedule = BalanceSchedule(feet, shorter, sides, cfg)
    assert balance_late_touchdown.search_window(shortened_schedule, 6, 10) is None
    assert balance_late_touchdown.search_window(shortened_schedule, 8, 10) is not None


@pytest.mark.parametrize(("unstable", "bad_ik"), [(True, False), (False, False), (True, True)])
def test_search_no_ik_until_td_minus_one_then_commit_and_hold(monkeypatch, unstable, bad_ik):
    feet, contacts, sides = clip()
    preview = feet.reshape(20, -1).copy()
    current = {"frame": 0}
    searches, gate_frames, ik_frames, committed = [], [], [], []

    class Kinematics:
        marker_heights = np.zeros(8)

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

    def ordinary_omni(frame, previous):
        assert len(committed) == frame
        if frame:
            np.testing.assert_array_equal(previous, committed[-1])
        current["frame"] = frame
        return preview[frame].copy()

    def gate(*_):
        frame = current["frame"]
        gate_frames.append(frame)
        # The last frame is safe; the previously accepted plan must still execute.
        return 0.1 if unstable and frame < 15 else 0.0

    def foot_ik(**kwargs):
        frame = kwargs["frame_idx"]
        assert frame >= 15  # No candidate/Jacobian IK on earlier swing frames.
        assert len(committed) == frame
        target = kwargs["balance_target"]
        np.testing.assert_array_equal(target.feet[sides == 0], feet[frame, sides == 0])
        ik_frames.append(frame)
        pose = target.feet.copy()
        if bad_ik:
            pose[sides == 1, 0] += 0.1
        return pose.reshape(-1), 0.0

    def search(evaluate, initial, cfg, **kwargs):
        frame = kwargs["frame"]
        searches.append(frame)
        # Late corrections keep the original speed bound, no fictitious quintic
        # smoothing across the unmodified earlier swing.
        assert evaluate(np.array([0.1, 0])) is None  # 3 m/s > 2 m/s
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        np.testing.assert_array_equal(candidate.payload["motion"][frame:], preview[frame:])
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    def commit(frame, pose):
        assert len(committed) == frame
        committed.append(pose.copy())

    r = SimpleNamespace(
        balance=BalanceConfig(enable=True, placement_optimizer="socp", touchdown_predictor="vhip"),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
        iterate=foot_ik,
        w_nominal_tracking_init=1.0,
        nominal_tracking_tau=10.0,
    )
    monkeypatch.setattr(balance_ipop, "xcom_distance", gate)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))
    monkeypatch.setattr(balance_socp, "search_socp", search)
    contexts = [SimpleNamespace(target=lambda _: (None, None, None)) for _ in preview]
    result, meta = balance_ipop.refine_ipop(
        r, preview, contexts, contacts, preview, None, True, nominal_frame=ordinary_omni, on_commit=commit
    )
    assert gate_frames == list(range(6, 16))
    assert searches == (list(range(6, 15)) if unstable else [])
    assert ik_frames == (list(range(15, 20)) if unstable else [])
    np.testing.assert_array_equal(result[:15], preview[:15])
    np.testing.assert_array_equal(result.reshape(20, 8, 3)[:, sides == 0], feet[:, sides == 0])
    if unstable and not bad_ik:
        np.testing.assert_allclose(result.reshape(20, 8, 3)[15:, sides == 1, 0], feet[15:, sides == 1, 0] + 0.02)
    else:
        np.testing.assert_array_equal(result, preview)
    if bad_ik:
        assert np.flatnonzero(meta["balance_plan_execution_failed"]).tolist() == list(range(15, 20))
        assert not meta["balance_converged"]
    else:
        assert not meta["balance_plan_execution_failed"].any()
    assert meta["balance_candidate_validation"] == "geometry_and_vhip_no_ik"
    assert np.flatnonzero(meta["balance_search_window_frames"]).tolist() == list(range(6, 16))


@pytest.mark.parametrize("window", [0, -1, True, 2.5])
def test_invalid_search_window(window):
    with pytest.raises(ValueError, match="touchdown_search_window_frames"):
        BalanceConfig(touchdown_search_window_frames=window)
