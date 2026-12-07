"""A missed planned XY is accepted; actual landing anchors stay fixed afterwards."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_leg_chain10, balance_socp


@pytest.mark.parametrize("fail_one_frame", [False, True])
def test_partial_foot_progress_latches_actual_landing_and_preserves_requested_plot(monkeypatch, fail_one_frame):
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (20, 1, 1))
    preview = feet.reshape(20, -1).copy()
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    landings = []

    class Kinematics:
        marker_heights = np.zeros(8)

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

    def execute(r, frame, motion, targets, sides, schedule, shifts, tracking, *, landing_sides=None):  # noqa: PLR0917
        if fail_one_frame and frame == 13:
            raise RuntimeError("hard stance could not be satisfied")
        actual = targets[frame].copy()
        mask = sides == 1
        center = actual[mask, 0].mean()
        if not contacts[frame, 1] or landing_sides[1]:
            actual[mask, 0] -= max(0, center - 0.01)  # Cannot reach requested 0.02 m.
        if landing_sides[1]:
            landings.append(frame)
        return actual.reshape(-1), np.array([0, 0, 0.7]), actual, 0.0  # Hard stance/Z is valid.

    def search(evaluate, initial, cfg, **kwargs):
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True, placement_optimizer="socp", touchdown_predictor="vhip", touchdown_ik_timing="leg_chain_10"
        ),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
    )
    monkeypatch.setattr(balance_ipop, "xcom_distance", lambda *_: 0.1)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))
    monkeypatch.setattr(balance_socp, "search_socp", search)
    monkeypatch.setattr(balance_leg_chain10, "execute", execute)
    result, meta = balance_ipop.refine_ipop(
        r, preview, [None] * 20, contacts, preview, None, True, nominal_frame=lambda t, _: preview[t].copy()
    )
    actual = result.reshape(20, 8, 3)
    assert landings == [16]
    np.testing.assert_allclose(actual[15:, 4:, 0].mean(axis=1), 0.01)
    np.testing.assert_array_equal(actual[:, :4], feet[:, :4])
    assert meta["balance_soft_foot_error_xy"][15, 1] == pytest.approx(0.01)
    np.testing.assert_allclose(meta["balance_foot_targets"][16, 4:, 0].mean(), 0.02)
    np.testing.assert_allclose(meta["balance_execution_foot_targets"][16, 4:, 0].mean(), 0.01)
    assert meta["balance_landing_error_xy"][1] == pytest.approx(0.01)
    assert meta["balance_landing_accepted"][1]
    assert np.flatnonzero(meta["balance_plan_execution_failed"]).tolist() == ([13] if fail_one_frame else [])
    if fail_one_frame:
        np.testing.assert_array_equal(result[13], preview[13])
        assert meta["balance_motion_fallback"][13] == "current_anchored_omni"
