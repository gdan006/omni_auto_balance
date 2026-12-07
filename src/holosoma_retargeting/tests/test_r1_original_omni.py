"""Fixed R1 landmarks must not change articulated model or frozen solver math."""
from pathlib import Path
import os
import mujoco
import numpy as np
from holosoma_retargeting.examples.robot_retarget_r1_original import R1OriginalConfig, prepare
from holosoma_retargeting.examples import robot_retarget as runner
from holosoma_retargeting.src.r1_original_omni import R1OriginalOmniStage
from holosoma_retargeting.src.omni_g1_frozen import InteractionMeshRetargeter as FrozenOmni

BASE = Path(__file__).resolve().parents[1] / 'holosoma_retargeting'


def test_fixed_model_and_solver_contract(monkeypatch):
    monkeypatch.chdir(BASE)
    cfg, _ = prepare(R1OriginalConfig())
    old = mujoco.MjModel.from_xml_path('models/r1/r1_26dof_balance.xml')
    new = mujoco.MjModel.from_xml_path('models/r1/r1_26dof_omni.xml')
    for name in ('jnt_axis', 'jnt_pos', 'jnt_range', 'body_mass', 'body_inertia', 'geom_pos', 'geom_size', 'geom_contype', 'geom_conaffinity'):
        np.testing.assert_array_equal(getattr(old, name), getattr(new, name))
    assert R1OriginalOmniStage.iterate is FrozenOmni.iterate
    assert R1OriginalOmniStage.solve_single_iteration is FrozenOmni.solve_single_iteration
    constants = runner.create_task_constants(cfg.robot_config, cfg.motion_data_config, cfg.task_config, 'robot_only')
    stage = R1OriginalOmniStage(**runner.build_retargeter_kwargs_from_config(cfg.retargeter, constants, None, 'robot_only'))
    transform = stage._build_transform_qdot_to_qvel_fast()
    np.testing.assert_array_equal(transform[6:, 7:], np.eye(26))
    assert stage.smooth_weight == .2
    assert not hasattr(stage, '_robot_tracking_offsets')
    assert not hasattr(stage, '_additional_cartesian_point_costs')
