"""Initial robot tracking calibration uses FK only; physical feet/source remain unchanged."""

import mujoco
import numpy as np
from dataclasses import replace

from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.examples import robot_retarget as rr
from holosoma_retargeting.examples.robot_retarget_r1_multiseed import (
    OmniHeight10mmMultiSeedRetargetingConfig, apply_r1_toe_targets,
)
from holosoma_retargeting.src.r1_robot_tracking_points import R1RobotPointNominalStage, R1RobotPointBalanceRetargeter
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


def make_stage():
    cfg = apply_r1_toe_targets(OmniHeight10mmMultiSeedRetargetingConfig(robot='r1', data_format='lafan'))
    constants = rr.create_task_constants(RobotConfig(robot_type='r1'), cfg.motion_data_config, cfg.task_config, 'robot_only')
    return R1RobotPointNominalStage(**rr.build_retargeter_kwargs_from_config(cfg.retargeter, constants, None, 'robot_only'))


def source_at_seed(stage, seed):
    data = mujoco.MjData(stage.robot_model)
    data.qpos[:] = seed
    mujoco.mj_forward(stage.robot_model, data)
    source = np.zeros((len(stage.demo_joints), 3))
    for i, (name, link) in enumerate(stage.laplacian_match_links.items()):
        source[stage.demo_joints.index(name)] = data.xpos[stage.robot_model.body(link).id] + [.01, -.02, .003 * i]
    return source


def test_initial_points_coincide_without_any_ik_or_model_edit(monkeypatch):
    stage = make_stage()
    seed = stage.robot_model.qpos0.copy()
    seed[2] = .8
    seed[11] = .2
    source = source_at_seed(stage, seed)
    original, original_seed = source.copy(), seed.copy()
    body_positions = stage.robot_model.body_pos.copy()
    def no_ik(*args, **kwargs):
        raise AssertionError('Calibration must not solve IK')
    monkeypatch.setattr(stage, 'iterate', no_ik)
    stage.calibrate_robot_points(source, seed)
    indices = [stage.demo_joints.index(name) for name in stage.laplacian_match_links]
    np.testing.assert_allclose(stage.robot_tracking_points(seed), source[indices], atol=1e-14)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(seed, original_seed)
    np.testing.assert_array_equal(stage.robot_model.body_pos, body_positions)
    assert stage.robot_model.nq == 33 and len(stage.demo_joints) == 22


def test_calibrated_jacobian_matches_fk_and_physical_contact_points_are_unmodified():
    stage = make_stage()
    seed = stage.robot_model.qpos0.copy()
    seed[2] = .8
    _, feet_before, _ = stage._calc_manipulator_jacobians(seed, stage.foot_links)
    stage.calibrate_robot_points(source_at_seed(stage, seed), seed)
    jac, positions, _ = stage._calc_manipulator_jacobians(seed, stage.laplacian_match_links)
    index = list(stage.laplacian_match_links).index('LeftToeBase')
    step = 1e-6
    plus, minus = seed.copy(), seed.copy()
    plus[11] += step
    minus[11] -= step
    finite = (stage.robot_tracking_points(plus)[index] - stage.robot_tracking_points(minus)[index]) / (2 * step)
    np.testing.assert_allclose(jac['LeftToeBase'][:, 11], finite, atol=1e-7)
    np.testing.assert_allclose(positions['LeftToeBase'], stage.robot_tracking_points(seed)[index], atol=1e-14)
    assert np.linalg.norm(stage.robot_tracking_points(plus)[index] - positions['LeftToeBase']) > 0
    _, feet_after, _ = stage._calc_manipulator_jacobians(seed, stage.foot_links)
    for name in feet_before:
        np.testing.assert_array_equal(feet_after[name], feet_before[name])


def test_normal_retarget_receives_original_source_and_calibration_persists(tmp_path, monkeypatch):
    stage = make_stage()
    seed = stage.robot_model.qpos0.copy()
    seed[2] = .8
    human = np.repeat(source_at_seed(stage, seed)[None], 3, axis=0)
    human[1:, :, 0] += np.array([.01, .02])[:, None]
    original = human.copy()
    dest = tmp_path / 'calibrated.npz'
    calls = []

    def iterate(self, **kwargs):
        calls.append(kwargs['frame_idx'])
        return seed.copy(), .1

    def nominal(self, **kwargs):
        np.testing.assert_array_equal(kwargs['human_joint_motions'], original)
        indices = [self.demo_joints.index(name) for name in self.laplacian_match_links]
        np.testing.assert_allclose(self.robot_tracking_points(seed), original[0, indices], atol=1e-14)
        self.iterate(frame_idx=0)
        np.savez(kwargs['dest_res_path'], qpos=np.repeat(seed[None], 3, axis=0), human_joints=original, fps=30.)
        return 'original-result'

    monkeypatch.setattr(OriginalOmniStage, 'iterate', iterate)
    monkeypatch.setattr(InteractionMeshRetargeter, 'retarget_motion', nominal)
    assert stage.retarget_motion(human_joint_motions=human, q_a_init=seed, dest_res_path=dest) == 'original-result'
    assert calls == [0]
    options = stage.balance_checkpoint_options(dest)
    for name, offset in stage._robot_tracking_offsets.items():
        np.testing.assert_array_equal(options['robot_tracking_offsets'][name], offset)
    with np.load(dest, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['human_joints'], original)
        assert saved['robot_tracking_calibration'].item() == 'initial_FK_no_IK'
    np.testing.assert_array_equal(human, original)
    rr.load_retargeted_checkpoint(dest, original, stage.nq, 30.)


def test_balance_restores_same_local_robot_points_from_checkpoint_metadata(tmp_path):
    nominal = make_stage()
    seed = nominal.robot_model.qpos0.copy()
    seed[2] = .8
    source = source_at_seed(nominal, seed)
    nominal.calibrate_robot_points(source, seed)
    checkpoint = tmp_path / 'calibration.npz'
    np.savez(checkpoint, **nominal.tracking_metadata())
    options = nominal.balance_checkpoint_options(checkpoint)
    cfg = apply_r1_toe_targets(OmniHeight10mmMultiSeedRetargetingConfig(robot='r1', data_format='lafan'))
    constants = rr.create_task_constants(RobotConfig(robot_type='r1'), cfg.motion_data_config, cfg.task_config, 'robot_only')
    config = replace(cfg.retargeter, balance=replace(cfg.retargeter.balance, enable=True))
    balance = R1RobotPointBalanceRetargeter(
        **rr.build_retargeter_kwargs_from_config(config, constants, None, 'robot_only'), **options)
    np.testing.assert_allclose(balance.robot_tracking_points(seed), nominal.robot_tracking_points(seed), atol=1e-14)
    q = seed.copy()
    q[11] += .2
    np.testing.assert_allclose(balance.robot_tracking_points(q), nominal.robot_tracking_points(q), atol=1e-14)
