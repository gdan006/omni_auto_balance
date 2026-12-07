"""Never solve the old foot target then solve a corrected target in the same frame."""

from types import SimpleNamespace

import holosoma_retargeting.src.interaction_mesh_retargeter as module
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_leg_chain10, balance_socp
from holosoma_retargeting.src.balance_source_offsets import hold_planted_source_offsets


def test_planted_source_translation_preserves_heading_and_other_leg():
    names = ["L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Knee", "R_Toe"]
    offsets = np.zeros((6, 3))
    offsets[4:, 0] = 0.01
    result = hold_planted_source_offsets(offsets, names, 0, np.array([0.03, -0.02]))
    np.testing.assert_array_equal(offsets[:4], 0)
    np.testing.assert_array_equal(result[4:], offsets[4:])
    np.testing.assert_array_equal(result[0], 0)
    np.testing.assert_allclose(result[1, :2], 0.35 * np.array([0.03, -0.02]))
    np.testing.assert_allclose(result[2, :2], [0.03, -0.02])
    np.testing.assert_allclose(result[3] - result[2], 0)  # Toe minus ankle direction is unchanged.


@pytest.mark.parametrize("with_flight", [False, True])
def test_source_offset_ramp_is_applied_before_one_ik_and_before_touchdown(monkeypatch, with_flight):
    p = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([p + [0, 0.09, 0], p + [0, -0.09, 0]]), (20, 1, 1))
    poses = feet.reshape(20, -1)
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    if with_flight:
        contacts[3:6] = False
    names = ["L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe"]
    calls = []
    seen_targets = []

    class Kinematics:
        marker_heights = np.zeros(8)

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

    def source_ik(frame, previous, offsets, target):
        calls.append((frame, offsets.copy()))
        seen_targets.append(target)
        pose = feet[frame].copy()
        if target is not None:
            for side in (0, 1):
                mask = np.array([0] * 4 + [1] * 4) == side
                if target.contacts[side] or target.soft_xy_sides[side]:
                    pose[mask] = target.feet[mask]
        return pose.reshape(-1)

    def forbidden(*args, **kwargs):
        raise AssertionError("No nominal IK then leg-correction IK is allowed")

    def search(evaluate, initial, cfg, **kwargs):
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True, placement_optimizer="socp", touchdown_predictor="vhip", touchdown_ik_timing="leg_chain_10"
        ),
        _balance_kinematics=Kinematics(),
        activate_foot_sticking=True,
        q_a_init_idx=-7,
        foot_sticking_tolerance=0.001,
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        laplacian_match_links=dict.fromkeys(names),
        _human_reference_feet=lambda *_: feet.copy(),
    )
    monkeypatch.setattr(balance_ipop, "xcom_distance", lambda *_: 0.1)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))
    monkeypatch.setattr(balance_socp, "search_socp", search)
    monkeypatch.setattr(balance_leg_chain10, "execute", forbidden)
    result, meta = balance_ipop.refine_ipop(
        r,
        poses,
        [SimpleNamespace(point_sides=np.zeros(8))] * 20,
        contacts,
        poses,
        None,
        True,
        nominal_frame=forbidden,
        source_frame=source_ik,
    )
    assert [i for i, _ in calls] == list(range(20))
    start = 7 if with_flight else 6
    np.testing.assert_allclose([off[7, 0] for _, off in calls[start:16]], np.arange(start - 5, 11) * 0.002)
    if with_flight:
        for frame in range(3, 6):
            assert seen_targets[frame] is None
            np.testing.assert_array_equal(calls[frame][1], 0)
        assert seen_targets[6] is None  # New landing; latch actual stance.
        assert seen_targets[7].fixed_stance_center  # Supported search has resumed.
        assert not meta["balance_triggered_frames"][3:6].any()
    # Source offsets must survive touchdown; otherwise the next Omni solve
    # immediately attracts the planted leg back to the original position.
    np.testing.assert_allclose([off[7, 0] for _, off in calls[17:]], 0.02)
    np.testing.assert_allclose([off[6, 0] for _, off in calls[17:]], 0.02)
    np.testing.assert_allclose(result.reshape(20, 8, 3)[15:, 4:, 0].mean(axis=1), 0.02)
    np.testing.assert_array_equal(result.reshape(20, 8, 3)[:, :4], feet[:, :4])
    assert meta["balance_frame_flow"] == "source_plan_add_offsets_single_omni_commit"
    assert meta["balance_stance_mode"] == "fixed_landing_center_free_yaw"


def test_source_point_offset_is_absolute_and_does_not_accumulate(monkeypatch):
    source = np.array(
        [
            [0, 0, 0.7],
            [-0.1, 0.1, 0.1],
            [0.1, -0.1, 0.1],
            [-0.5, -0.5, 0],
            [-0.5, 0.5, 0],
            [0.5, -0.5, 0],
            [0.5, 0.5, 0],
        ]
    )
    source.setflags(write=False)
    context = module.SourceBalanceContext(source, np.array([-1, 0, 1]), source[3:])
    original_create = module.create_interaction_mesh
    recorded = []

    def capture(vertices):
        recorded.append(vertices.copy())
        return original_create(vertices)

    monkeypatch.setattr(module, "create_interaction_mesh", capture)
    offsets = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0, 0]])
    context.target_point_offsets(offsets)
    context.target_point_offsets(offsets)
    np.testing.assert_array_equal(recorded[0], recorded[1])
    np.testing.assert_array_equal(recorded[0][1], source[1] + offsets[1])
    np.testing.assert_array_equal(recorded[0][3:], source[3:])
    np.testing.assert_array_equal(context.vertices, source)
