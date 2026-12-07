"""IK rejection must not duplicate the whole previous frame when Omni can move."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_leg_chain10, balance_socp


@pytest.mark.parametrize("leg_failure", ["exception", "residual"])
def test_source_motion_continues_with_fixed_support_when_leg_ik_always_fails(monkeypatch, leg_failure):
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (20, 1, 1))
    poses = np.c_[feet.reshape(20, -1), np.arange(20) * 0.01]  # Last value is an upper-body joint.
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    projections = []
    leg_calls = []

    class Kinematics:
        marker_heights = np.zeros(8)

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q[:, :24].reshape(-1, 8, 3).copy()

        def forward(self, q):
            return np.array([0, 0, 0.7]), q[:24].reshape(8, 3).copy()

    def ordinary(frame, _previous):
        trial = poses[frame].copy()
        if frame >= 6:
            trial[:24].reshape(8, 3)[:4, 0] += 0.003 * (frame - 5)
        return trial

    def anchored_omni(frame, previous, target):
        projections.append(frame)
        trial = ordinary(frame, previous)
        mask = target.contacts[np.array([0] * 4 + [1] * 4)]
        trial[:24].reshape(8, 3)[mask] = target.feet[mask]
        return trial

    def fail_leg(r, frame, motion, targets, sides, schedule, shifts, tracking, **kwargs):  # noqa: PLR0917
        leg_calls.append(frame)
        assert motion[frame, -1] == pytest.approx(frame * 0.01)
        if leg_failure == "exception":
            raise RuntimeError("injected leg IK failure")
        pose = motion[frame].copy()
        return pose, *r._balance_kinematics.forward(pose), 0.1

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
    monkeypatch.setattr(balance_leg_chain10, "execute", fail_leg)
    result, metadata = balance_ipop.refine_ipop(
        r,
        poses,
        [None] * 20,
        contacts,
        poses,
        None,
        True,
        nominal_frame=ordinary,
        nominal_stance_frame=anchored_omni,
    )
    np.testing.assert_allclose(result[:, -1], np.arange(20) * 0.01)
    assert np.all(np.any(np.diff(result, axis=0) != 0, axis=1))
    np.testing.assert_array_equal(result[6:, :24].reshape(-1, 8, 3)[:, :4], feet[6:, :4])
    assert projections == list(range(6, 20))
    assert leg_calls == list(range(6, 20))
    assert metadata["balance_plan_execution_failed"][6:].all()
    assert set(metadata["balance_motion_fallback"][6:]) == {"current_anchored_omni"}
    assert metadata["balance_landing_source"][1] == "omni_fallback"
    assert metadata["balance_landing_accepted"][1]
    assert not metadata["balance_converged"]
