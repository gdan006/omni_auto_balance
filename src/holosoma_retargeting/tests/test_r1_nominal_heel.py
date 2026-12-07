"""Paired heel landmarks enrich only nominal Omni; no extra costs/constraints."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.examples import robot_retarget as rr
from holosoma_retargeting.examples import robot_retarget_smooth_legs as runner
from holosoma_retargeting.examples.robot_retarget_r1_multiseed import (
    OmniHeight10mmMultiSeedRetargetingConfig,
    apply_r1_toe_targets,
)
from holosoma_retargeting.src.balance_r1_multiseed import R1MultiSeedRetargeter
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.r1_nominal_heel import (
    R1NominalHeelPointStage,
    estimate_source_heel,
    prepare_nominal_heel_model,
)


def test_only_two_nonphysical_landmarks_added_without_altering_geometry_or_dofs(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'holosoma_retargeting/models/r1/r1_26dof.xml'
    tree = ET.parse(source)
    tree.getroot().find('compiler').set('meshdir', str(source.parent))
    xml = tmp_path / 'r1.xml'
    tree.write(xml)
    urdf = xml.with_suffix('.urdf')
    shutil.copyfile(source.with_suffix('.urdf'), urdf)
    original_bytes = xml.read_bytes()
    path, heels, templates = prepare_nominal_heel_model(urdf)
    old = mujoco.MjModel.from_xml_path(str(xml))
    model = mujoco.MjModel.from_xml_path(str(path.with_suffix('.xml')))
    assert model.nbody == old.nbody + 2
    assert model.nq == old.nq == 33 and model.ngeom == old.ngeom
    np.testing.assert_array_equal(model.jnt_qposadr, old.jnt_qposadr)
    np.testing.assert_allclose(model.body_mass.sum(), old.body_mass.sum(), rtol=0, atol=1e-12)
    assert xml.read_bytes() == original_bytes
    assert len(heels) == len(templates) == 2
    for heel in heels:
        assert model.body_geomnum[model.body(heel).id] == 0
    assert R1NominalHeelPointStage.iterate is OriginalOmniStage.iterate
    assert R1NominalHeelPointStage.solve_single_iteration is OriginalOmniStage.solve_single_iteration


def test_virtual_heel_transforms_with_source_foot_not_with_ground():
    template = dict(ankle=np.array([0., 0., .06]), toe=np.array([.12, 0., .02]),
                    knee=np.array([-.03, 0., .4]), heel=np.array([-.05, 0., .01]))
    angle = .4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    translation = np.array([1., 2., .35])
    scale = 1.3
    def transform(p):
        return scale * (rotation @ p) + translation
    actual = estimate_source_heel(transform(template['ankle'])[None], transform(template['toe'])[None],
                                  transform(template['knee'])[None], template)
    np.testing.assert_allclose(actual[0], transform(template['heel']))
    assert actual[0, 2] > .3  # No implicit snap to the ground.


def test_source_augmentation_and_checkpoint_remain_compatible_with_balance(tmp_path, monkeypatch):
    cfg = apply_r1_toe_targets(OmniHeight10mmMultiSeedRetargetingConfig(robot='r1', data_format='lafan'))
    constants = rr.create_task_constants(RobotConfig(robot_type='r1'), cfg.motion_data_config, cfg.task_config, 'robot_only')
    original_names = list(constants.DEMO_JOINTS)
    r = R1NominalHeelPointStage(**rr.build_retargeter_kwargs_from_config(cfg.retargeter, constants, None, 'robot_only'))
    assert constants.DEMO_JOINTS == original_names and len(r.demo_joints) == len(original_names) + 2
    assert r.laplacian_match_links['L_Heel'] == 'left_nominal_heel_point'
    human = np.zeros((3, len(original_names), 3))
    for (ankle, toe, knee), template in zip(r._source_foot_indices, r._heel_templates, strict=True):
        human[:, ankle] = template['ankle']
        human[:, toe] = template['toe']
        human[:, knee] = template['knee']
    destination = tmp_path / 'test.npz'
    captured = []
    translation = np.array([0., 0., -.06])
    monkeypatch.setattr('holosoma_retargeting.src.r1_nominal_heel.target_height_translation',
                        lambda *_: translation.copy())

    def retarget(self, **kwargs):
        captured.append(kwargs['human_joint_motions'].copy())
        np.savez(kwargs['dest_res_path'], qpos=np.tile(self.robot_model.qpos0, (3, 1)),
                 human_joints=kwargs['human_joint_motions'], fps=30.)
        return 'done'

    monkeypatch.setattr(InteractionMeshRetargeter, 'retarget_motion', retarget)
    original = human.copy()
    assert r.retarget_motion(human_joint_motions=human, dest_res_path=destination) == 'done'
    assert captured[0].shape == (3, len(original_names) + 2, 3)
    np.testing.assert_allclose(captured[0][:, :len(original_names)], original + translation)
    np.testing.assert_array_equal(human, original)
    with np.load(destination, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['human_joints'], original)
        assert saved['nominal_heel_source_points'].shape == (3, 2, 3)
        assert not saved['nominal_heel_height_penalty'].item()
        assert not saved['nominal_heel_extra_constraints'].item()
        np.testing.assert_array_equal(saved['nominal_target_translation_xyz'], translation)
        np.testing.assert_array_equal(saved['qpos'], np.tile(r.robot_model.qpos0, (3, 1)))
    np.testing.assert_array_equal(r.balance_checkpoint_options(destination)['source_target_translation_xyz'], translation)
    motion, _ = rr.load_retargeted_checkpoint(destination, original, r.nq, 30.)
    assert motion.shape == (3, 33)


def test_runner_routes_paired_heel_landmarks_to_nominal_only(tmp_path, monkeypatch):
    cfg = runner.SmoothLegRetargetingConfig(robot='r1', task_type='robot_only', data_format='lafan',
                                          task_name='test', save_dir=tmp_path)
    calls = []

    def main(current):
        selected = runner.robot_retarget.InteractionMeshRetargeter
        calls.append(selected)
        if len(calls) == 1:
            assert selected is R1NominalHeelPointStage and not current.retargeter.balance.enable
            current.save_dir.mkdir(parents=True, exist_ok=True)
            np.savez(current.save_dir / 'test.npz', qpos=np.zeros((5, 33)), fps=30.,
                     nominal_target_translation_xyz=[0., 0., -.06])
        else:
            assert selected.func is R1MultiSeedRetargeter and current.retargeter.balance.enable
            np.testing.assert_array_equal(selected.keywords['source_target_translation_xyz'], [0., 0., -.06])
            with np.load(current.resume_retargeted, allow_pickle=False) as saved:
                assert saved['nominal_stage_name'].item() == 'R1NominalHeelPointStage'

    monkeypatch.setattr(runner.robot_retarget, 'main', main)
    runner.run(cfg, nominal_retargeter_class=R1NominalHeelPointStage, balance_retargeter_class=R1MultiSeedRetargeter)
    assert len(calls) == 2


def test_old_nominal_checkpoint_cannot_silently_mix_target_conventions(tmp_path):
    checkpoint = tmp_path / 'old.npz'
    np.savez(checkpoint, qpos=np.zeros((2, 33)))
    with pytest.raises(ValueError, match='rerun without --resume-retargeted'):
        R1NominalHeelPointStage.balance_checkpoint_options(checkpoint)
