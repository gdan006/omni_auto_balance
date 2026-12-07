"""Configuration types for viser visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ViserConfig:
    """Configuration for viser player visualization.

    This follows the pattern from holosoma's config_types.
    Uses a flat structure with default values.
    """

    qpos_npz: str = "rt_results/OMOMO_new/box_parallel/sub8_largebox_051_original.npz"
    """Path to .npz file with qpos data."""

    robot_urdf: str = "models/g1/g1_29dof.urdf"
    """Path to robot URDF file."""

    object_urdf: str | None = None
    """Path to object URDF file (optional)."""

    fps: int = 30
    """Frames per second for playback."""

    assume_object_in_qpos: bool = True
    """Whether object pose is included in qpos array."""

    loop: bool = False
    """Whether to loop playback."""

    show_meshes: bool = True
    """Whether to show mesh visualizations."""

    show_motion_annotations: bool = True
    """Show current corrected/original CoM and algorithm support hull, without trails."""

    support_contact_mode: Literal["recorded", "omni"] = "recorded"
    """Use saved hull policy, or replay the original Omni source contact schedule."""

    show_foot_placements: bool = False
    """Compare current original/reference feet and actual feet after IK."""

    original_qpos_npz: str | None = None
    """Original Omni motion for its pre-correction CoM; auto-detect matching lafan_omni_original output."""

    robot_xml: str | None = None
    """Robot-only MuJoCo XML; defaults to the robot URDF path with a .xml suffix."""

    stance_speed_threshold: float = 0.08
    """Maximum sole-center speed in m/s for estimated support."""

    min_stance_frames: int = 3
    """Minimum consecutive stable frames for estimated support."""

    support_radius: float = 0.15
    """Legacy circle setting; the current overlay uses the recorded algorithm hull and margins."""

    grid_width: float = 8.0
    """Grid width for visualization."""

    grid_height: float = 8.0
    """Grid height for visualization."""

    visual_fps_multiplier: int = 2
    """Visual FPS multiplier for interpolation."""

    min_fps: int = 1
    """Minimum FPS setting."""

    max_fps: int = 240
    """Maximum FPS setting."""

    min_interp_mult: int = 1
    """Minimum interpolation multiplier."""

    max_interp_mult: int = 8
    """Maximum interpolation multiplier."""
