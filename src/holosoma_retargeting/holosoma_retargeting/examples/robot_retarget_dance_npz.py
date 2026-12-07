"""Adapt the R1 dance export to the existing G1 smooth-leg retargeter."""

import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np
import tyro
import yaml
from scipy.spatial.transform import Rotation

from holosoma_retargeting.config_types.data_type import (
    DEMO_JOINTS_REGISTRY,
    JOINTS_MAPPINGS,
    TOE_NAMES_BY_FORMAT,
    MotionDataConfig,
)
from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_smooth_legs import SmoothLegRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import run as run_smooth

PACKAGE = Path(__file__).resolve().parents[1]
FORMAT = "r1_dance_body"
SOURCE_POINTS = {
    "Spine1": "pelvis",
    "LeftUpLeg": "left_hip_pitch_link",
    "RightUpLeg": "right_hip_pitch_link",
    "LeftLeg": "left_knee_link",
    "RightLeg": "right_knee_link",
    "LeftArm": "left_shoulder_roll_link",
    "RightArm": "right_shoulder_roll_link",
    "LeftForeArm": "left_elbow_link",
    "RightForeArm": "right_elbow_link",
    "LeftFoot": "left_ankle_pitch_link",
    "RightFoot": "right_ankle_pitch_link",
    "LeftToeBase": "left_ankle_roll_link",
    "RightToeBase": "right_ankle_roll_link",
    "LeftHand": "left_wrist_roll_link",
    "RightHand": "right_wrist_roll_link",
}


def register_format():
    # This process only; existing format definitions and runners stay unchanged.
    DEMO_JOINTS_REGISTRY[FORMAT] = list(SOURCE_POINTS)
    JOINTS_MAPPINGS[FORMAT, "g1"] = dict(JOINTS_MAPPINGS["lafan", "g1"])
    TOE_NAMES_BY_FORMAT[FORMAT] = ["LeftToeBase", "RightToeBase"]


@dataclass
class DanceNPZConfig(SmoothLegRetargetingConfig):
    task_type: str = "robot_only"
    task_name: str = "doremon"
    data_format: str = FORMAT
    data_path: Path = Path("demo_data/dance_robot")
    save_dir: Path | None = Path("demo_results/g1/dance_smooth_legs/doremon")
    input_motion: Path = Path("dance/slot_3_doremon_goc_4096env_end75_home_20261021/doremon.npz")
    source_model: Path = Path("models/r1/r1_29dof_original.xml")
    frame_limit: int = 0
    """0: full motion; positive: take the first N frames."""
    prepare_only: bool = False
    """Validate and write source landmarks; do not run retargeting."""


def source_landmarks(motion, model_path, joint_names):
    """Verify body order against R1 FK before assigning anatomical names."""
    tree = ET.parse(model_path).getroot()
    # FK only: no mesh loading, actuator simulation, policy or collision checks.
    for parent in tree.iter():
        for child in list(parent):
            if child.tag in ("asset", "geom", "actuator", "sensor", "contact"):
                parent.remove(child)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    data = mujoco.MjData(model)
    positions = np.asarray(motion["body_pos_w"], dtype=float)
    quaternions = np.asarray(motion["body_quat_w"], dtype=float)
    angles = np.asarray(motion["joint_pos"], dtype=float)
    if positions.ndim != 3 or positions.shape[1:] != (25, 3) or len(positions) < 2:
        raise ValueError("Expected R1 body_pos_w with shape (T>=2, 25, 3)")
    if quaternions.shape != (*positions.shape[:2], 4) or angles.shape != (len(positions), 24):
        raise ValueError("R1 quaternion/joint dimensions do not match body_pos_w")
    if not all(np.isfinite(a).all() for a in (positions, quaternions, angles)):
        raise ValueError("Non-finite source motion")
    if not np.allclose(np.linalg.norm(quaternions, axis=-1), 1, atol=1e-3):
        raise ValueError("Source body quaternions must be unit wxyz quaternions")
    if len(joint_names) != 24 or len(set(joint_names)) != 24:
        raise ValueError("Metadata must list 24 distinct source joint names")
    columns = []
    for name in joint_names:
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if index < 0 or model.jnt_type[index] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Unknown/non-hinge source joint: {name}")
        columns.append(model.jnt_qposadr[index])
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, 26)]
    for frame in np.unique(np.linspace(0, len(positions) - 1, min(12, len(positions)), dtype=int)):
        data.qpos[:] = model.qpos0
        data.qpos[:3] = positions[frame, 0]
        data.qpos[3:7] = quaternions[frame, 0]
        data.qpos[columns] = angles[frame]
        mujoco.mj_forward(model, data)
        error = np.max(np.abs(data.xpos[1:26] - positions[frame]))
        if error > 1e-4:
            raise ValueError(f"Source body order/model mismatch at frame {frame}: {error:.6f} m")
    landmarks = []
    for semantic, body in SOURCE_POINTS.items():
        index = body_names.index(body)
        point = positions[:, index].copy()
        if "ToeBase" in semantic:
            # R1's virtual toe target, also used in the local 26-DoF model.
            point += Rotation.from_quat(quaternions[:, index], scalar_first=True).apply([0.11, 0, -0.035])
        landmarks.append(point)
    return np.stack(landmarks, axis=1), quaternions[0, 0].copy()


def run(cfg):
    register_format()
    if cfg.robot != "g1" or cfg.task_type != "robot_only":
        raise ValueError("This adapter supports R1 dance export -> G1, robot_only")
    if cfg.frame_limit < 0:
        raise ValueError("frame_limit must be >= 0")
    metadata = yaml.safe_load(cfg.input_motion.with_name("onnx_metadata.yaml").read_text())
    joint_names = metadata["framework_metadata"]["joint_names"].split(",")
    with np.load(cfg.input_motion, allow_pickle=False) as source:
        fps = float(np.asarray(source["fps"]).item())
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Source fps must be positive and finite")
        landmarks, root_quat = source_landmarks(source, cfg.source_model, joint_names)
    if cfg.frame_limit:
        landmarks = landmarks[:cfg.frame_limit]
    if len(landmarks) < 2:
        raise ValueError("Retargeting requires at least two frames")
    cfg.data_format = FORMAT
    cfg.motion_data_config = MotionDataConfig(data_format=FORMAT, robot_type="g1")
    cfg.retargeter = replace(cfg.retargeter, balance=replace(cfg.retargeter.balance, fps=fps))
    cfg.data_path.mkdir(parents=True, exist_ok=True)
    destination = cfg.data_path / f"{cfg.task_name}.npz"
    np.savez_compressed(destination, global_joint_positions=landmarks, height=1.23, fps=fps,
                        source_root_quat_wxyz=root_quat, source_file=str(cfg.input_motion.resolve()))
    print(f"R1 source -> G1: {len(landmarks)} frames, {fps:g} Hz; source landmarks: {destination}", flush=True)
    if cfg.prepare_only:
        print("Prepared source only; no IK/retargeting run.")
        return
    initial_factory = robot_retarget._compute_q_init_base

    def initialize(task_type, data_format, human_joints, object_poses, constants, retargeter=None):
        if task_type == "robot_only" and data_format == FORMAT:
            return np.concatenate([human_joints[0, 0], root_quat, np.zeros(constants.ROBOT_DOF)])
        return initial_factory(task_type, data_format, human_joints, object_poses, constants, retargeter)

    robot_retarget._compute_q_init_base = initialize
    try:
        run_smooth(cfg)
    finally:
        robot_retarget._compute_q_init_base = initial_factory


if __name__ == "__main__":
    register_format()
    run(tyro.cli(DanceNPZConfig))
