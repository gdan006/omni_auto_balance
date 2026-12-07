"""R1 sole geometry adaptation must not change original dynamics or G1 settings."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.config_types.retargeter import RetargeterConfig
from holosoma_retargeting.examples.robot_retarget_r1_multiseed import (
    OmniHeight10mmMultiSeedRetargetingConfig,
    apply_r1_toe_targets,
)
from holosoma_retargeting.examples.robot_retarget_smooth_legs import omni_leg_collision_config
from holosoma_retargeting.src.balance import RobotBalanceKinematics, sole_polygon
from holosoma_retargeting.src.balance_contact_velocity import urdf_velocity_limits
from holosoma_retargeting.src.balance_leg_chain import identify_leg
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.balance_r1_multiseed import R1MultiSeedRetargeter, prepare_r1_balance_model


def test_r1_adapter_preserves_joints_mass_and_builds_each_foot_hull(tmp_path):
    source = Path(__file__).resolve().parents[1] / "holosoma_retargeting/models/r1/r1_26dof.xml"
    tree = ET.parse(source)
    tree.getroot().find('compiler').set('meshdir', str(source.parent))
    xml = tmp_path / 'r1_26dof.xml'
    tree.write(xml)
    urdf = xml.with_suffix('.urdf')
    shutil.copyfile(source.with_suffix('.urdf'), urdf)
    original_xml, original_urdf = xml.read_bytes(), urdf.read_bytes()
    path, links = prepare_r1_balance_model(urdf)
    original = mujoco.MjModel.from_xml_path(str(xml))
    model = mujoco.MjModel.from_xml_path(str(path.with_suffix('.xml')))
    assert xml.read_bytes() == original_xml and urdf.read_bytes() == original_urdf
    assert original.nq == model.nq == 33 and original.nv == model.nv == 32
    np.testing.assert_array_equal(original.jnt_qposadr, model.jnt_qposadr)
    assert original.body_mass.sum() == model.body_mass.sum()
    assert len(urdf_velocity_limits(path, model)[0]) == 26
    kin = RobotBalanceKinematics(model, links)
    np.testing.assert_allclose(kin.marker_heights, .005)
    _, feet = kin.forward(model.qpos0.copy())
    for side in ('left', 'right'):
        indices = [i for i, name in enumerate(links) if name.startswith(side)]
        assert len(sole_polygon(feet[indices], 0.)) == 4
        chain = identify_leg(model, np.array(kin.foot_ids)[indices], model.qpos0.copy())
        assert len(chain.qpos_indices) == 6
        # A 5 mm sphere radius must be subtracted before testing contact.
        for index in indices:
            body = kin.foot_ids[index]
            assert model.body_mass[body] == 0
            geom = model.geom(links[index]).id
            assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE
            assert model.geom_contype[geom] == 1
            assert model.geom_conaffinity[geom] == 1


def test_r1_collision_policy_uses_same_supported_leg_names_without_mutating_config():
    config = RetargeterConfig()
    g1 = omni_leg_collision_config(config, 'g1')
    r1 = omni_leg_collision_config(config, 'r1')
    assert len(r1.self_collision.pairs) == 36
    assert r1 == g1
    assert not config.self_collision.enable


def test_r1_lafan_uses_prior_toe_fix_without_mutating_baseline_registry():
    cfg = OmniHeight10mmMultiSeedRetargetingConfig(robot='r1', data_format='lafan')
    fixed = apply_r1_toe_targets(cfg)
    mapping = fixed.motion_data_config.resolved_joints_mapping
    assert mapping['LeftToeBase'] == 'left_toe_target'
    assert mapping['RightToeBase'] == 'right_toe_target'
    assert MotionDataConfig(data_format='lafan', robot_type='r1').resolved_joints_mapping['LeftToeBase'] == 'left_toe_target'
    custom = MotionDataConfig(data_format='lafan', robot_type='r1', joints_mapping={'LeftToeBase': 'custom'})
    cfg.motion_data_config = custom
    assert apply_r1_toe_targets(cfg).motion_data_config.resolved_joints_mapping == {'LeftToeBase': 'custom'}


def test_r1_lafan_matches_all_smplh_tracking_correspondences():
    lafan = MotionDataConfig(data_format='lafan', robot_type='r1').resolved_joints_mapping
    smplh = MotionDataConfig(data_format='smplh', robot_type='r1').resolved_joints_mapping
    pairs = {
        'Spine1': 'Pelvis', 'LeftUpLeg': 'L_Hip', 'RightUpLeg': 'R_Hip',
        'LeftLeg': 'L_Knee', 'RightLeg': 'R_Knee', 'LeftArm': 'L_Shoulder',
        'RightArm': 'R_Shoulder', 'LeftForeArm': 'L_Elbow', 'RightForeArm': 'R_Elbow',
        'LeftFoot': 'L_Ankle', 'RightFoot': 'R_Ankle', 'LeftToeBase': 'L_Toe',
        'RightToeBase': 'R_Toe', 'LeftHand': 'L_Wrist', 'RightHand': 'R_Wrist',
    }
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1]
                                          / 'holosoma_retargeting/models/r1/r1_26dof.xml'))
    assert set(lafan) == set(pairs)
    for source, equivalent in pairs.items():
        assert lafan[source] == smplh[equivalent]
        assert model.body(lafan[source]).id > 0
    assert all('heel' not in name.lower() for name in lafan.values())


def test_hovering_r1_keeps_grounding_request_but_does_not_get_hull(monkeypatch):
    r = R1MultiSeedRetargeter.__new__(R1MultiSeedRetargeter)
    r._rate_sides = np.repeat([0, 1], 4)
    r._balance_kinematics = SimpleNamespace(marker_heights=np.full(8, .005))
    r.balance = SimpleNamespace(ground_height=0.)
    r.omni_height = SimpleNamespace(maximum_clearance=.010)
    source = np.array([[False, False], [True, True]])
    feet = np.zeros((2, 8, 3))
    feet[..., 2] = .065
    monkeypatch.setattr(OmniHeight10mmMultiSeedRetargeter, '_estimate_contacts',
                        lambda *_: (np.zeros_like(source), {'source_floor': 0.}))
    requests, _ = r._estimate_contacts(source, np.zeros((2, 2, 3)), feet, r._rate_sides, 30., 0., None)
    np.testing.assert_array_equal(requests, source)
    assert not r._current_support_contacts(feet[1], requests[1]).any()
