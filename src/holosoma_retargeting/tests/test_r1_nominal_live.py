"""Live observation must preserve the nominal solver's inputs and outputs."""

from types import SimpleNamespace

import numpy as np
import mujoco
from pathlib import Path

from holosoma_retargeting.examples import robot_retarget_r1_nominal_live as live
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage


def test_live_observer_preserves_solver_result(monkeypatch):
    observer = live.LiveNominalR1.__new__(live.LiveNominalR1)
    observer._live_pause = SimpleNamespace(value=False)
    observer._live_status = SimpleNamespace(content='')
    observer._live_frame, observer._live_iteration, observer._live_delay = -1, 0, 0.
    drawn, calls = [], []
    observer.draw_q = drawn.append
    marker_draws = []
    observer._live_fk_points = lambda pose: pose[:3][None].copy()
    observer.draw_keypoints = lambda points, **kwargs: marker_draws.append((points, kwargs))
    pose = np.arange(33, dtype=float)
    result = (pose, 1.25)

    def solve(self, *args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(OriginalOmniStage, 'solve_single_iteration', solve)
    assert observer.solve_single_iteration('original-input', frame_idx=12) is result
    assert calls == [(('original-input',), {'frame_idx': 12})]
    assert drawn[0] is pose
    np.testing.assert_array_equal(marker_draws[0][0], pose[:3][None])
    assert marker_draws[0][1]['name'] == 'robot_kpts'
    assert observer._live_iteration == 1 and '12' in observer._live_status.content


def test_live_runner_disables_balance_and_restores_factory(monkeypatch):
    cfg = live.NominalLiveConfig(robot='r1', data_format='lafan')
    factory = live.robot_retarget.InteractionMeshRetargeter
    calls = []

    def main(current):
        calls.append(current)
        assert not current.retargeter.balance.enable
        assert current.retargeter.visualize and current.retargeter.debug
        assert live.robot_retarget.InteractionMeshRetargeter.func is live.LiveCalibratedR1

    monkeypatch.setattr(live.robot_retarget, 'main', main)
    live.run(cfg)
    assert len(calls) == 1
    assert live.robot_retarget.InteractionMeshRetargeter is factory


def test_live_nominal_uses_original_omni_without_source_alignment_or_heel_stage():
    assert live.LiveNominalR1.iterate is OriginalOmniStage.iterate
    assert live.LiveNominalR1.retarget_motion is OriginalOmniStage.retarget_motion
    assert not hasattr(live.LiveNominalR1, 'align_source')
    cfg = live.apply_r1_toe_targets(live.NominalLiveConfig(robot='r1', data_format='lafan'))
    mapping = cfg.motion_data_config.resolved_joints_mapping
    assert mapping['LeftHand'] == 'left_wrist_tracking_target'
    assert mapping['Spine1'] == 'pelvis_tracking_target'


def test_live_marker_fk_tracks_current_pose_without_touching_solver_state():
    observer = live.LiveNominalR1.__new__(live.LiveNominalR1)
    path = Path(__file__).resolve().parents[1] / 'holosoma_retargeting/models/r1/r1_26dof.xml'
    observer.robot_model = mujoco.MjModel.from_xml_path(str(path))
    observer.robot_data = mujoco.MjData(observer.robot_model)
    observer._live_marker_data = mujoco.MjData(observer.robot_model)
    observer._live_marker_ids = [observer.robot_model.body('left_toe_target').id]
    solver_before = observer.robot_data.qpos.copy()
    q0 = observer.robot_model.qpos0.copy()
    q1 = q0.copy()
    q1[observer.robot_model.jnt_qposadr[observer.robot_model.joint('left_ankle_pitch_joint').id]] += .2
    first = observer._live_fk_points(q0)
    second = observer._live_fk_points(q1)
    assert np.linalg.norm(second - first) > .01
    np.testing.assert_array_equal(observer.robot_data.qpos, solver_before)
    fresh = mujoco.MjData(observer.robot_model)
    fresh.qpos[:] = q1
    mujoco.mj_forward(observer.robot_model, fresh)
    np.testing.assert_allclose(second, fresh.xpos[observer._live_marker_ids])
