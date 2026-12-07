"""Diagnostic cached-motion path never runs nominal IK or double-processes source joints."""

import json
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.examples import test_saved_omni_angles as quick


def saved_motion(tmp_path, frames=6):
    path = tmp_path / "saved.npz"
    q = np.zeros((frames, 36))
    q[:, 2:4] = [.7, 1]
    human = np.arange(frames * 22 * 3).reshape(frames, 22, 3) / 100
    np.savez(path, qpos=q, human_joints=human, fps=30., cost=.5)
    return path, q, human


def test_saved_source_crop_preserves_exact_original_alignment(tmp_path):
    path, q, human = saved_motion(tmp_path)
    loaded, source, fps, cost = quick.load_saved_source(path, 5)
    np.testing.assert_array_equal(loaded, q[:5])
    np.testing.assert_array_equal(source, human[:5])
    assert fps == 30 and cost == .5
    with pytest.raises(ValueError, match="Expected"):
        quick.load_saved_source(path, 10)


def test_dispatch_uses_saved_processed_source_and_restores_hooks(tmp_path, monkeypatch):
    path, _, human = saved_motion(tmp_path)
    cfg = quick.QuickAngleConfig(saved_omni=path, frames=5, save_dir=tmp_path / "output")
    original = (quick.robot_retarget.load_motion_data, quick.robot_retarget.preprocess_motion_data,
                quick.robot_retarget.InteractionMeshRetargeter)
    called = []

    def main(current):
        source, poses, scale = quick.robot_retarget.load_motion_data()
        np.testing.assert_array_equal(source, human[:5])
        np.testing.assert_array_equal(quick.robot_retarget.preprocess_motion_data(source, None, []), source)
        assert poses.shape == (5, 7) and scale == 1
        assert current.resume_retargeted.exists() and current.retargeter.self_collision.enable
        assert isinstance(quick.robot_retarget.InteractionMeshRetargeter, partial)
        assert quick.robot_retarget.InteractionMeshRetargeter.func is quick.SavedOmniAngleTest
        called.append(True)

    monkeypatch.setattr(quick.robot_retarget, "main", main)
    quick.run(cfg)
    assert called
    assert original == (quick.robot_retarget.load_motion_data, quick.robot_retarget.preprocess_motion_data,
                        quick.robot_retarget.InteractionMeshRetargeter)


def test_diagnostic_dispatch_requires_saved_motion_without_nominal_rebuild(monkeypatch):
    calls = []

    def core(self, *args, **kwargs):
        calls.append(kwargs["initial_motion"])
        return "used saved motion"

    monkeypatch.setattr(quick.InteractionMeshRetargeter, "retarget_motion", core)
    saved = np.zeros((5, 36))
    assert quick.SavedOmniAngleTest.retarget_motion(SimpleNamespace(), initial_motion=saved) == "used saved motion"
    assert calls[0] is saved
    with pytest.raises(ValueError, match="nominal IK must not run"):
        quick.SavedOmniAngleTest.retarget_motion(SimpleNamespace())


def test_diagnostic_calls_only_angled_double_support_pass(monkeypatch):
    motion = np.zeros((5, 36))
    feet = np.zeros((5, 8, 3))
    r = SimpleNamespace(
        _balance_kinematics=SimpleNamespace(trajectory=lambda q: (np.zeros((5, 3)), feet)),
        foot_links=[f"{side}_{i}" for side in ["left", "right"] for i in range(4)],
    )
    calls = []

    def angle_pass(self, candidate, metadata, *args):
        calls.append(True)
        metadata["balance_com_hull_ds_events"] = [json.dumps(dict(attempts=[dict(angle_deg=15, accepted=True)]))]
        return candidate, metadata

    monkeypatch.setattr(quick.ForwardCenterRetargeter, "_refine_double_support", angle_pass)
    output, metadata = quick.SavedOmniAngleTest._refine_balance(
        r, motion, [], [{"L_Toe": True, "R_Toe": True}] * 5, motion, None, True,
    )
    assert output is motion and calls == [True]
    assert metadata["balance_quick_test_angled_attempts"] == metadata["balance_quick_test_angled_accepted"] == 1
    assert metadata["balance_quick_test_untouched_frames_not_revalidated"]
    assert metadata["balance_converged"] is False
