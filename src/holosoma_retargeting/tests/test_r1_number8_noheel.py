"""Menu item 8 ablation must retain the old source, mapping and Z translation."""

import mujoco
import numpy as np

from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.examples import robot_retarget as rr
from holosoma_retargeting.examples.robot_retarget_r1_number8_noheel import (
    Number8Config, Number8NoHeelStage, LiveNumber8NoHeel, number8_mapping,
)
from holosoma_retargeting.examples.robot_retarget_r1_nominal_live import LiveNominalR1
from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage


def test_menu8_mapping_is_local_and_keeps_old_bodies():
    cfg = number8_mapping(Number8Config(robot='r1', data_format='lafan'))
    mapping = cfg.motion_data_config.resolved_joints_mapping
    assert mapping['Spine1'] == 'pelvis_link'
    assert mapping['LeftArm'] == 'left_shoulder_roll_link'
    assert mapping['LeftHand'] == 'left_wrist_roll_link'
    assert mapping['LeftToeBase'] == 'left_toe_target'
    assert MotionDataConfig(data_format='lafan', robot_type='r1').resolved_joints_mapping['Spine1'] == 'pelvis_tracking_target'
    assert LiveNumber8NoHeel.solve_single_iteration is LiveNominalR1.solve_single_iteration
    assert Number8NoHeelStage.iterate is OriginalOmniStage.iterate


def test_only_heel_points_removed_while_old_z_and_solver_output_are_preserved(tmp_path, monkeypatch):
    cfg = number8_mapping(Number8Config(robot='r1', data_format='lafan'))
    constants = rr.create_task_constants(RobotConfig(robot_type='r1'), cfg.motion_data_config, cfg.task_config, 'robot_only')
    human = np.random.default_rng(10).normal(size=(4, 22, 3))
    translation = np.array([0., 0., -.05259034744590337])
    reference = tmp_path / 'old.npz'
    np.savez(reference, human_joints=human, nominal_target_translation_xyz=translation)
    stage = Number8NoHeelStage(reference_nominal=reference,
                              **rr.build_retargeter_kwargs_from_config(cfg.retargeter, constants, None, 'robot_only'))
    base = mujoco.MjModel.from_xml_path('models/r1/r1_26dof.xml')
    assert stage.robot_model.nbody == base.nbody
    assert len(stage.demo_joints) == 22 and len(stage.laplacian_match_links) == 15
    output = tmp_path / 'new.npz'
    pose = np.tile(stage.robot_model.qpos0, (len(human), 1))

    def solve(self, **kwargs):
        np.testing.assert_array_equal(kwargs['human_joint_motions'], human + translation)
        np.savez(kwargs['dest_res_path'], qpos=pose, human_joints=kwargs['human_joint_motions'], fps=30.)
        return 'same-solver'

    monkeypatch.setattr(InteractionMeshRetargeter, 'retarget_motion', solve)
    assert stage.retarget_motion(human_joint_motions=human, dest_res_path=output) == 'same-solver'
    with np.load(output, allow_pickle=False) as result:
        np.testing.assert_array_equal(result['human_joints'], human)
        np.testing.assert_array_equal(result['qpos'], pose)
        np.testing.assert_array_equal(result['nominal_target_translation_xyz'], translation)
        assert not result['nominal_extra_heel_points'].item()
