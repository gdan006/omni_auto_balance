"""Kinematic annotations for a retargeted MuJoCo motion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


@dataclass(frozen=True)
class MotionAnnotations:
    com: np.ndarray  # (T, 3), robot-only center of mass in world coordinates
    feet: np.ndarray  # (T, 2, 3), left and right sole centers in world coordinates
    stance: np.ndarray  # (T, 2), estimated left and right support states


@dataclass(frozen=True)
class SupportRegion:
    side: int  # 0 = left, 1 = right
    start: int  # inclusive frame index
    stop: int  # exclusive frame index
    center_xy: np.ndarray  # (2,), median sole position during this stance


def support_regions(feet: np.ndarray, stance: np.ndarray) -> tuple[SupportRegion, ...]:
    """Group consecutive support frames into one circular region per footfall."""
    if feet.ndim != 3 or feet.shape[1:] != (2, 3) or stance.shape != feet.shape[:2]:
        raise ValueError("Expected feet shape (T, 2, 3) and stance shape (T, 2).")
    regions = []
    for side in range(2):
        edges = np.diff(np.r_[False, stance[:, side], False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        stops = np.flatnonzero(edges == -1)
        for start, stop in zip(starts, stops):
            center_xy = np.median(feet[start:stop, side, :2], axis=0)
            regions.append(SupportRegion(side, int(start), int(stop), center_xy))
    return tuple(sorted(regions, key=lambda region: (region.start, region.side)))


def com_inside_support(com: np.ndarray, regions: tuple[SupportRegion, ...], radius: float) -> np.ndarray:
    """Return whether each COM XY point lies inside any active support circle."""
    if com.ndim != 2 or com.shape[1] != 3:
        raise ValueError("Expected COM shape (T, 3).")
    if radius <= 0:
        raise ValueError("Support radius must be positive.")
    inside = np.zeros(len(com), dtype=bool)
    for region in regions:
        delta = com[region.start : region.stop, :2] - region.center_xy
        inside[region.start : region.stop] |= np.sum(delta * delta, axis=1) <= radius * radius
    return inside


def analyze_motion(
    qpos: np.ndarray,
    robot_xml: str | Path,
    robot_dof: int,
    fps: float,
    *,
    max_stance_speed: float = 0.08,
    min_stance_frames: int = 3,
) -> MotionAnnotations:
    """Compute robot COM and estimate support from stable foot positions.

    The robot-only XML is used even when an object pose follows the robot qpos.
    Stance is a kinematic estimate; qpos alone cannot provide contact forces.
    """
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    robot_nq = 7 + robot_dof
    if model.nq != robot_nq or qpos.ndim != 2 or qpos.shape[1] < robot_nq:
        raise ValueError(
            f"Robot XML expects {model.nq} qpos values; motion must contain at least "
            f"{robot_nq} robot values (7 base + {robot_dof} joints)."
        )
    if fps <= 0:
        raise ValueError("Motion FPS must be positive.")
    if max_stance_speed < 0 or min_stance_frames < 1:
        raise ValueError("Stance speed must be nonnegative and min_stance_frames must be positive.")

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        raise ValueError("Robot XML must contain a pelvis body for robot-only COM.")

    foot_ids: list[list[int]] = []
    for side in ("left", "right"):
        names = [f"{side}_ankle_roll_sphere_{i}_link" for i in range(1, 6)]
        names += [f"{side}_foot_sphere_{i}_link" for i in range(1, 6)]
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in names]
        ids = [body_id for body_id in ids if body_id >= 0]
        if not ids:
            raise ValueError(f"No sole contact bodies found for {side} foot in {robot_xml}.")
        foot_ids.append(ids)

    data = mujoco.MjData(model)
    n_frames = len(qpos)
    com = np.empty((n_frames, 3), dtype=np.float64)
    feet = np.empty((n_frames, 2, 3), dtype=np.float64)
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose[:robot_nq]
        mujoco.mj_forward(model, data)
        com[frame] = data.subtree_com[pelvis_id]
        for side, ids in enumerate(foot_ids):
            sole_points = data.xpos[ids]
            feet[frame, side, :2] = sole_points[:, :2].mean(axis=0)
            feet[frame, side, 2] = sole_points[:, 2].min()

    stance = np.zeros((n_frames, 2), dtype=bool)
    if n_frames > 1:
        # Central differences avoid labeling a foot at the start of a step from
        # a single noisy sample. Require a short stable run as well.
        xy_velocity = np.gradient(feet[:, :, :2], axis=0) * fps
        speed = np.linalg.norm(xy_velocity, axis=2)
        stationary = speed <= max_stance_speed
        for side in range(2):
            starts = np.flatnonzero(np.diff(np.r_[False, stationary[:, side], False].astype(int)) == 1)
            ends = np.flatnonzero(np.diff(np.r_[False, stationary[:, side], False].astype(int)) == -1)
            for start, end in zip(starts, ends):
                if end - start >= min_stance_frames:
                    stance[start:end, side] = True

    return MotionAnnotations(com=com, feet=feet, stance=stance)
