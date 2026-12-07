"""R1 export mapping, metadata validation and dispatch without running retargeting."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import yaml
from holosoma_retargeting.examples import robot_retarget_dance_npz as adapter


@pytest.fixture
def source():
    model_path = adapter.PACKAGE / "models/r1/r1_29dof_original.xml"
    tree = ET.parse(model_path).getroot()
    for parent in tree.iter():
        for child in list(parent):
            if child.tag in ("asset", "geom", "actuator", "sensor", "contact"):
                parent.remove(child)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    data = mujoco.MjData(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, 25)]
    positions, quats, angles = [], [], []
    for frame in range(4):
        data.qpos[:] = model.qpos0
        data.qpos[:3] = [frame * 0.02, -0.2, 0.8]
        data.qpos[3:7] = [np.cos(0.4), 0, 0, np.sin(0.4)]
        data.qpos[7:31] = 0.1 * np.sin(np.arange(24) + frame)
        mujoco.mj_forward(model, data)
        positions.append(data.xpos[1:26].copy())
        quats.append(data.xquat[1:26].copy())
        angles.append(data.qpos[7:31].copy())
    return dict(body_pos_w=np.array(positions), body_quat_w=np.array(quats),
                joint_pos=np.array(angles), fps=np.array([50.])), names, model_path


def test_anatomical_mapping_and_rotated_toe_offset(source):
    motion, names, model = source
    points, quaternion = adapter.source_landmarks(motion, model, names)
    np.testing.assert_allclose(points[:, 0], motion["body_pos_w"][:, 0])
    index = list(adapter.SOURCE_POINTS).index("LeftToeBase")
    np.testing.assert_allclose(np.linalg.norm(points[:, index] - motion["body_pos_w"][:, 6], axis=1),
                               np.linalg.norm([0.11, 0, -0.035]))
    np.testing.assert_allclose(quaternion, motion["body_quat_w"][0, 0])


def test_wrong_body_order_is_rejected(source):
    motion, names, model = source
    motion["body_pos_w"][:, [1, 4]] = motion["body_pos_w"][:, [4, 1]]
    with pytest.raises(ValueError, match="order/model mismatch"):
        adapter.source_landmarks(motion, model, names)


def test_unknown_joint_is_rejected(source):
    motion, names, model = source
    names[0] = "missing_joint"
    with pytest.raises(ValueError, match="Unknown/non-hinge"):
        adapter.source_landmarks(motion, model, names)


def test_dispatch_keeps_source_fps_orientation_and_restores_initializer(source, tmp_path, monkeypatch):
    motion, names, model = source
    input_path = tmp_path / "doremon.npz"
    np.savez(input_path, **motion)
    input_path.with_name("onnx_metadata.yaml").write_text(
        yaml.safe_dump({"framework_metadata": {"joint_names": ",".join(names)}})
    )
    cfg = adapter.DanceNPZConfig(input_motion=input_path, source_model=model, data_path=tmp_path / "prepared",
                                 frame_limit=3)
    original = adapter.robot_retarget._compute_q_init_base
    called = []

    def fake_retarget(current):
        assert current.retargeter.balance.fps == 50
        with np.load(current.data_path / "doremon.npz") as prepared:
            assert prepared["global_joint_positions"].shape == (3, 15, 3)
            constants = type("Constants", (), {"ROBOT_DOF": 29})()
            initial = adapter.robot_retarget._compute_q_init_base(
                "robot_only", adapter.FORMAT, prepared["global_joint_positions"], None, constants
            )
            np.testing.assert_allclose(initial[3:7], motion["body_quat_w"][0, 0])
        called.append(True)

    monkeypatch.setattr(adapter, "run_smooth", fake_retarget)
    adapter.run(cfg)
    assert called and adapter.robot_retarget._compute_q_init_base is original
