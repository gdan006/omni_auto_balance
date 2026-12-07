"""Read true original Omni poses for synchronized pre-correction CoM/XCoM markers."""

import re
from pathlib import Path

import mujoco
import numpy as np

from holosoma_retargeting.src.balance_human_preview import causal_velocity


def xcom_from_com(com, fps, ground):
    """Same kinematic XCoM expression and causal derivative as the activation gate."""
    velocity = np.array([causal_velocity(com, frame, 1 / fps) for frame in range(len(com))])
    height = com[:, 2] - ground
    result = np.full((len(com), 2), np.nan)
    valid = height > 0
    result[valid] = com[valid, :2] + velocity[valid, :2] / np.sqrt(9.81 / height[valid, None])
    return result


def _load_original_com(config, qpos, robot_dof, fps):
    """Never treat pre_ik_seed/qpos_before_balance as an original retargeted motion."""
    current_name = getattr(config, "qpos_npz", None)
    if current_name is None:
        return None, 0, "Original Omni file not specified"
    current = Path(current_name).resolve()
    explicit = getattr(config, "original_qpos_npz", None)
    match = re.fullmatch(r"(.+)_f(\d+)_n(\d+)", current.stem)
    source_name = match[1] if match else current.stem
    reference = Path(explicit).resolve() if explicit else None
    if reference is None:
        if any(parent.name == "lafan_omni_original" for parent in current.parents):
            reference = current
        else:
            for parent in current.parents:
                candidate = parent / "lafan_omni_original" / source_name / f"{source_name}.npz"
                if candidate.is_file():
                    reference = candidate
                    break
    if reference is None:
        return None, 0, "Original Omni unavailable; supply --original-qpos-npz"
    with np.load(reference, allow_pickle=False) as saved:
        poses = saved["qpos"].copy()
        original_fps = float(saved["fps"]) if "fps" in saved else fps
        if not np.isclose(original_fps, fps):
            raise ValueError("Original Omni FPS differs from the displayed motion")
        start = int(match[2]) if match and len(poses) > len(qpos) else 0
        stop = start + len(qpos)
        if len(poses) < stop:
            raise ValueError("Original Omni does not cover all displayed frames")
        if "human_joints" in saved:
            with np.load(current, allow_pickle=False) as current_data:
                if "human_joints" in current_data:
                    human = current_data["human_joints"]
                    original_human = saved["human_joints"][start:stop]
                    if human.shape != original_human.shape or not np.allclose(human, original_human, atol=1e-6):
                        raise ValueError("Original Omni and displayed file have different human source frames")
    xml = config.robot_xml or str(Path(config.robot_urdf).with_suffix(".xml"))
    model = mujoco.MjModel.from_xml_path(xml)
    if model.nq != 7 + robot_dof or poses.ndim != 2 or poses.shape[1] < model.nq:
        raise ValueError("Original Omni poses do not match the displayed robot model")
    roots = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if not len(roots) or model.jnt_qposadr[roots[0]] != 0:
        raise ValueError("Original Omni CoM needs the floating robot root at qpos[0:7]")
    data = mujoco.MjData(model)
    root = int(model.jnt_bodyid[roots[0]])
    # Include preceding samples before selecting a clip, preserving its true velocity.
    com = np.empty((stop, 3))
    for frame, pose in enumerate(poses[:stop]):
        data.qpos[:] = pose[: model.nq]
        mujoco.mj_forward(model, data)
        com[frame] = data.subtree_com[root]
    if not np.isfinite(com).all():
        raise ValueError("Nonfinite original Omni CoM")
    return com, start, f"{reference.name} (original Omni CoM)"


def load_original_com(config, qpos, robot_dof, fps):
    """Actual baseline CoM from forward kinematics; no velocity offset."""
    com, start, label = _load_original_com(config, qpos, robot_dof, fps)
    return (None if com is None else com[start:]), label


def load_original_xcom(config, qpos, robot_dof, fps, ground):
    """Retain the XCoM loader for callers explicitly requesting XCoM."""
    com, start, label = _load_original_com(config, qpos, robot_dof, fps)
    return (None if com is None else xcom_from_com(com, fps, ground)[start:]), label
