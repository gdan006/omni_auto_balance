"""R1 source registration is fixed, heel-free, and shared with the balance mesh."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.examples import robot_retarget as rr
from holosoma_retargeting.examples.robot_retarget_r1_multiseed import (
    OmniHeight10mmMultiSeedRetargetingConfig, apply_r1_toe_targets,
)
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.balance_r1_multiseed import R1MultiSeedRetargeter
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter, SourceBalanceContext
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.r1_source_frame0 import R1SourceFrame0Stage


def make_stage():
    cfg = apply_r1_toe_targets(OmniHeight10mmMultiSeedRetargetingConfig(robot='r1', data_format='lafan'))
    constants = rr.create_task_constants(RobotConfig(robot_type='r1'), cfg.motion_data_config, cfg.task_config, 'robot_only')
    return R1SourceFrame0Stage(**rr.build_retargeter_kwargs_from_config(cfg.retargeter, constants, None, 'robot_only'))


def test_registration_matches_fk_and_preserves_each_source_displacement():
    stage = make_stage()
    human = np.random.default_rng(4).normal(size=(5, len(stage.demo_joints), 3))
    seed = stage.robot_model.qpos0.copy()
    seed[:3] = [.2, -.4, .8]
    original, original_seed = human.copy(), seed.copy()
    aligned, offsets, robot_points = stage.align_source(human, seed)
    indices = [stage.demo_joints.index(name) for name in stage.laplacian_match_links]
    np.testing.assert_allclose(aligned[0, indices], robot_points, atol=1e-14)
    np.testing.assert_allclose(np.diff(aligned, axis=0), np.diff(human, axis=0), atol=1e-14)
    for frame in range(len(human)):
        np.testing.assert_allclose(aligned[frame] - human[frame], offsets, atol=1e-14)
    np.testing.assert_array_equal(human, original)
    np.testing.assert_array_equal(seed, original_seed)
    assert len(stage.demo_joints) == 22
    assert all('heel' not in name.lower() for name in stage.laplacian_match_links)
    assert all('heel' not in model_name.lower() for model_name in stage.laplacian_match_links.values())
    baseline = mujoco.MjModel.from_xml_path('models/r1/r1_26dof.xml')
    assert stage.robot_model.nbody == baseline.nbody
    assert stage.robot_model.ngeom == baseline.ngeom
    np.testing.assert_array_equal(stage.robot_model.body_mass, baseline.body_mass)
    assert stage.solve_single_iteration.__func__ is OriginalOmniStage.solve_single_iteration


def test_checkpoint_keeps_raw_source_and_persists_calibration_without_pose_edit(tmp_path, monkeypatch):
    stage = make_stage()
    human = np.random.default_rng(9).normal(size=(4, len(stage.demo_joints), 3))
    seed = stage.robot_model.qpos0.copy()
    seed[2] = .8
    # The fitted pose is deliberately distinct from the zero-joint seed.
    fitted = seed.copy()
    fitted[7:13] = [.15, -.1, .05, .4, -.2, .03]
    expected, offsets, _ = stage.align_source(human, fitted)
    solved = np.tile(fitted, (len(human), 1))
    destination = tmp_path / 'nominal.npz'
    calls = []

    def original_iterate(self, **kwargs):
        frame = kwargs['frame_idx']
        calls.append(frame)
        if frame == 0:
            np.testing.assert_array_equal(self._frame0_working_source, human)
            assert self._frame0_registration is None
        else:
            np.testing.assert_allclose(self._frame0_working_source, expected)
        return solved[frame].copy(), .25

    def nominal(self, **kwargs):
        np.testing.assert_array_equal(kwargs['human_joint_motions'], human)
        np.testing.assert_array_equal(kwargs['q_a_init'], seed)
        for frame in range(len(human)):
            self.iterate(frame_idx=frame)
        np.testing.assert_allclose(kwargs['human_joint_motions'], expected)
        np.savez(kwargs['dest_res_path'], qpos=solved, human_joints=kwargs['human_joint_motions'], fps=30.)
        return 'unchanged-solver-result'

    monkeypatch.setattr(OriginalOmniStage, 'iterate', original_iterate)
    monkeypatch.setattr(InteractionMeshRetargeter, 'retarget_motion', nominal)
    assert stage.retarget_motion(human_joint_motions=human, q_a_init=seed, dest_res_path=destination) == 'unchanged-solver-result'
    assert calls == list(range(len(human)))  # No second frame-zero solve.
    assert not stage._frame0_registration_active
    with np.load(destination, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['human_joints'], human)
        np.testing.assert_array_equal(saved['qpos'], solved)
        np.testing.assert_allclose(saved['nominal_source_point_offsets_xyz'], offsets)
        np.testing.assert_array_equal(saved['nominal_source_frame0_aligned'], expected[0])
        np.testing.assert_array_equal(saved['nominal_robot_frame0_reference_qpos'], saved['qpos'][0])
        assert saved['nominal_frame0_ik_source'].item() == 'unmodified_human_source'
        assert not saved['nominal_frame0_ik_repeated'].item()
        assert not saved['nominal_extra_heel_points'].item()
    options = stage.balance_checkpoint_options(destination)['source_point_offsets']
    for index, name in enumerate(stage.demo_joints):
        np.testing.assert_allclose(options[name], offsets[index])
    rr.load_retargeted_checkpoint(destination, human, stage.nq, 30.)


def test_balance_uses_same_fixed_offsets_and_does_not_move_floor_or_checkpoint(monkeypatch):
    stage = R1MultiSeedRetargeter.__new__(R1MultiSeedRetargeter)
    stage._source_target_translation_xyz = np.zeros(3)
    stage._source_point_offsets = {'a': np.array([1., 2., 3.]), 'b': np.array([-.1, -.2, -.3])}
    stage.laplacian_match_links = {'b': 'robot_b', 'a': 'robot_a'}
    body = np.array([[0., 0., .5], [.2, .3, .6]])
    floor = np.array([[-1., 0., 0.], [1., 0., 0.]])
    context = SourceBalanceContext(np.vstack([body, floor]), np.array([0, 1]), floor)
    motion = np.zeros((3, 33))

    def refine(self, current, contexts, *_args, **_kwargs):
        np.testing.assert_array_equal(current, motion)
        np.testing.assert_allclose(contexts[0].vertices[:2], body + [stage._source_point_offsets['b'], stage._source_point_offsets['a']])
        np.testing.assert_array_equal(contexts[0].vertices[2:], floor)
        return current.copy(), {}

    monkeypatch.setattr(OmniHeight10mmMultiSeedRetargeter, '_refine_balance', refine)
    output, metadata = stage._refine_balance(motion, [context], [], [], [], True)
    np.testing.assert_array_equal(output, motion)
    np.testing.assert_array_equal(context.vertices[:2], body)
    assert metadata['balance_source_body_height_alignment'] == 'fixed_frame0_fitted_robot_fk_offsets'


def test_g1_and_old_r1_checkpoints_are_not_silently_reconfigured(tmp_path):
    with pytest.raises(ValueError, match='R1-only'):
        R1SourceFrame0Stage(task_constants=SimpleNamespace(ROBOT_TYPE='g1'))
    checkpoint = tmp_path / 'old.npz'
    np.savez(checkpoint, nominal_target_translation_xyz=np.zeros(3))
    with pytest.raises(ValueError, match='rerun without --resume-retargeted'):
        R1SourceFrame0Stage.balance_checkpoint_options(checkpoint)
    np.savez(checkpoint, nominal_source_alignment='fixed_frame0_robot_fk_offsets')
    with pytest.raises(ValueError, match='rerun without --resume-retargeted'):
        R1SourceFrame0Stage.balance_checkpoint_options(checkpoint)
