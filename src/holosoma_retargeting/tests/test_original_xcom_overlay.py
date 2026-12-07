"""Original XCoM comes from actual baseline poses, never corrected or seed poses."""

from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.src.original_xcom_overlay import load_original_com, load_original_xcom, xcom_from_com


def test_original_xcom_uses_causal_velocity_and_real_height():
    com = np.tile([0.0, 0.0, 0.7], (6, 1))
    com[:, 0] = np.arange(6) * 0.01
    result = xcom_from_com(com, 30, 0.0)
    assert result[0, 0] == 0
    np.testing.assert_allclose(result[1:, 0], com[1:, 0] + 0.3 / np.sqrt(9.81 / 0.7))
    np.testing.assert_allclose(result[:, 1], 0.0)


def test_autodetect_loads_true_original_poses_and_aligns_clip_velocity(tmp_path):
    xml = tmp_path / "robot.xml"
    xml.write_text(
        '<mujoco><worldbody><body name="pelvis"><freejoint/>'
        '<geom type="sphere" size=".05" mass="1"/></body></worldbody></mujoco>'
    )
    original = tmp_path / "lafan_omni_original/dance2_subject1/dance2_subject1.npz"
    original.parent.mkdir(parents=True)
    q = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (10, 1))
    q[:, 0] = np.arange(10) * 0.01
    human = np.zeros((10, 22, 3))
    np.savez(original, qpos=q, human_joints=human, fps=30)
    current = tmp_path / "lafan_dance_suite/dance2_subject1/dance2_subject1_f3_n5.npz"
    current.parent.mkdir(parents=True)
    # Current robot and seed poses are deliberately unrelated to the baseline.
    np.savez(
        current,
        qpos=np.ones((5, 7)),
        qpos_before_balance=np.ones((5, 7)) * 99,
        qpos_before_balance_kind="pre_ik_seed",
        human_joints=human[3:8],
        fps=30,
    )
    cfg = SimpleNamespace(qpos_npz=str(current), original_qpos_npz=None, robot_xml=str(xml))
    result, label = load_original_xcom(cfg, np.ones((5, 7)), 0, 30, 0.0)
    expected = np.column_stack([q[:, 0], np.zeros(10), np.full(10, 0.7)])
    np.testing.assert_allclose(result, xcom_from_com(expected, 30, 0.0)[3:8])
    assert "dance2_subject1.npz" in label
    assert result[0, 0] > q[3, 0]  # Preceding baseline frames supply the true start velocity.
    baseline_com, _ = load_original_com(cfg, np.ones((5, 7)), 0, 30)
    np.testing.assert_allclose(baseline_com, expected[3:8])  # CoM has no velocity displacement.
    with pytest.raises(ValueError, match="FPS"):
        load_original_xcom(cfg, np.ones((5, 7)), 0, 60, 0.0)


def test_no_baseline_does_not_substitute_seed_pose(tmp_path):
    current = tmp_path / "motion.npz"
    np.savez(current, qpos_before_balance=np.ones((5, 7)), qpos_before_balance_kind="pre_ik_seed")
    result, label = load_original_xcom(SimpleNamespace(qpos_npz=str(current)), np.zeros((5, 7)), 0, 30, 0.0)
    assert result is None
    assert "--original-qpos-npz" in label
