"""Configuration types for retargeter settings."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class BalanceConfig:
    """Frame-wise XCoM touchdown placement followed by IK and ZMP checks."""

    enable: bool = False
    placement_optimizer: Literal["qp", "ipop", "socp"] = "qp"
    socp_step_size: float = 0.02
    socp_fd_step: float = 0.001
    socp_min_step: float = 0.00001
    ipop_population: int = 6
    ipop_restart_stagnation: int = 3
    ipop_sigma: float = 0.03
    ipop_seed: int = 42
    foot_position_weight: float = 0.1
    foot_weight_after_edit: float = 0.2
    balance_distance_weight: float = 1.0
    ik_target_mode: Literal["source_mesh", "foot_cost"] = "source_mesh"
    """Edit the human source mesh, or use the previous separate swing-foot cost."""
    touchdown_predictor: Literal["constant_zmp", "lookahead", "vhip"] = "constant_zmp"
    preview_source: Literal["auto", "human", "saved"] = "auto"
    """Human motion supplies lookahead without a saved robot clip; auto keeps explicit saved input compatible."""
    human_preview_velocity_time: float = 0.2
    """Seconds for matching current robot velocity to the human-motion preview."""
    fps: float = 30.0
    horizon_frames: int = 30
    """IK lookahead; extended to include the next touchdown and derivative samples."""
    max_iterations: int = 10
    """Maximum placement/IK/check iterations at each frame."""
    touchdown_ik_timing: Literal["pre_touchdown", "continuous", "leg_chain_5", "leg_chain_10"] = "pre_touchdown"
    """Search near touchdown and defer foot correction to touchdown-1, or use the previous flow."""
    touchdown_search_window_frames: int = 10
    """Search on the last N swing frames before the next scheduled touchdown."""
    leg_stance_shift_ratio: float = 0.15
    """Soft stance-point displacement relative to swing correction, leg_chain_10 only."""
    leg_stance_point_weight: float = 0.1
    """Soft interior stance-point cost relative to swing-point cost; foot anchors stay hard."""
    ik_iterations: int = 10
    ground_height: float = 0.0
    plane_tolerance: float = 0.03
    max_step_adjustment: float = 0.12
    max_leg_reach_xy: float = 0.65
    max_swing_speed: float = 2.0
    support_margin: float = 0.005
    """Inward offset in metres of the support hull and next touchdown footprint."""
    xcom_support_padding: float = 0.02
    """Foot-search outward XY buffer for XCoM/DCM; never enlarges the ZMP support region."""
    ik_swing_weight: float = 1000.0
    xcom_trigger_threshold: float = 0.01
    """Current-frame XCoM distance that starts the correction loop; metres."""
    xcom_tolerance: float = 0.01
    zmp_tolerance: float = 0.005
    contact_tolerance: float = 0.001
    fail_on_nonconvergence: bool = True

    def __post_init__(self) -> None:
        if self.preview_source not in ("auto", "human", "saved"):
            raise ValueError("Unknown balance.preview_source")
        if self.touchdown_ik_timing not in ("pre_touchdown", "continuous", "leg_chain_5", "leg_chain_10"):
            raise ValueError("Unknown balance.touchdown_ik_timing")
        if not 0 <= self.leg_stance_shift_ratio <= 1:
            raise ValueError("balance.leg_stance_shift_ratio must be between 0 and 1")
        if not 0 <= self.leg_stance_point_weight <= 1:
            raise ValueError("balance.leg_stance_point_weight must be between 0 and 1")
        if self.placement_optimizer not in ("qp", "ipop", "socp"):
            raise ValueError("Unknown balance.placement_optimizer")
        if min(self.socp_step_size, self.socp_fd_step, self.socp_min_step) <= 0:
            raise ValueError("SOCP step sizes must be positive")
        if self.ipop_population < 2 or self.ipop_restart_stagnation < 1 or self.ipop_seed < 0:
            raise ValueError("Invalid balance IPOP population/stagnation/seed")
        if not 0 < self.foot_weight_after_edit <= 1:
            raise ValueError("balance.foot_weight_after_edit must be in (0, 1]")
        if min(self.ipop_sigma, self.foot_position_weight, self.balance_distance_weight) <= 0:
            raise ValueError("Balance IPOP sigma and objective weights must be positive")
        if self.touchdown_predictor not in ("constant_zmp", "lookahead", "vhip"):
            raise ValueError("Unknown balance.touchdown_predictor")
        if self.ik_target_mode not in ("source_mesh", "foot_cost"):
            raise ValueError("balance.ik_target_mode must be source_mesh or foot_cost")
        for name in ("horizon_frames", "max_iterations", "ik_iterations", "touchdown_search_window_frames"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"balance.{name} must be a positive integer")
        if self.horizon_frames < 3:
            raise ValueError("balance.horizon_frames must be at least 3")
        for name, value in vars(self).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"balance.{name} must be finite")
        for name in (
            "fps",
            "human_preview_velocity_time",
            "plane_tolerance",
            "max_step_adjustment",
            "max_leg_reach_xy",
            "max_swing_speed",
            "ik_swing_weight",
            "xcom_trigger_threshold",
            "xcom_tolerance",
            "zmp_tolerance",
            "contact_tolerance",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"balance.{name} must be positive")
        if self.support_margin < 0:
            raise ValueError("balance.support_margin must be nonnegative")
        if self.xcom_support_padding < 0:
            raise ValueError("balance.xcom_support_padding must be nonnegative")


@dataclass(frozen=True)
class FootLockConfig:
    """Configuration for explicit frame-range based foot locking constraints."""

    enable: bool = False
    """Whether to enforce explicit frame-range based foot locking constraints."""

    windows: dict[str, list[tuple[int, int] | tuple[int, int, float]]] | None = None
    """Per-foot inclusive frame windows for locking.
    Each window is (start, end) or (start, end, z_floor).
    If z_floor is given per-window, it overrides the global z_floor for that window.
    Example: {"L_Toe": [(30, 60, 0.15)], "R_Toe": [(10, 20), (80, 95, 0.30)]}"""

    z_floor: float = 0.0
    """Default floor height used by Z pinning constraints (overridden by per-window z)."""

    tolerance: float = 5e-3
    """Tolerance for Z floor pinning constraints."""


@dataclass(frozen=True)
class SelfCollisionConfig:
    """Configuration for self-collision avoidance constraints."""

    enable: bool = False
    """Whether to enforce self-collision constraints."""

    pairs: list[tuple[str, str]] = field(default_factory=list)
    """Body name pairs to check for self-collision.
    Example: [("left_elbow_link", "left_knee_link"), ("left_wrist_yaw_link", "left_knee_link")]"""

    windows: list[tuple[int, int]] | None = None
    """Inclusive frame windows during which self-collision is enforced.
    If None, enforced on all frames.
    Example: [(50, 120)] means only enforce on frames 50..120."""

    tolerance: float = 0.02
    """Minimum distance (meters) to maintain between body pairs."""


@dataclass(frozen=True)
class RetargeterConfig:
    """Configuration for retargeter parameters.

    These parameters control the retargeting optimization process.
    """

    q_a_init_idx: int = -7
    """Index in robot's configuration where optimization variables start.
    -7: starts from floating base, -3: starts from translation of floating base,
    0: starts from actuated DOF, 12: starts from waist, 15: starts from left shoulder"""

    balance: BalanceConfig = field(default_factory=BalanceConfig)
    """Optional offline CoM/ZMP preview and future foot-placement refinement."""

    activate_joint_limits: bool = True
    """Whether to enforce joint limits during retargeting."""

    activate_obj_non_penetration: bool = True
    """Whether to enforce object non-penetration constraints."""

    activate_foot_sticking: bool = True
    """Whether to enforce foot sticking constraints."""

    penetration_tolerance: float = 0.001
    """Tolerance for penetration when enforcing non-penetration constraints."""

    foot_sticking_tolerance: float = 1e-3
    """Tolerance for foot sticking constraints in x, y."""

    foot_lock: FootLockConfig = field(default_factory=FootLockConfig)
    """Configuration for explicit frame-range based foot locking."""

    step_size: float = 0.2
    """Trust region for each SQP iteration."""

    smooth_weight: float = 0.2
    """Weight for keeping joint changes close to the previous frame."""

    visualize: bool = False
    """Whether to visualize the retargeting process."""

    debug: bool = False
    """Whether to enable debug mode."""

    self_collision: SelfCollisionConfig = field(default_factory=SelfCollisionConfig)
    """Configuration for self-collision avoidance."""

    w_nominal_tracking_init: float = 5.0
    """Initial weight for nominal tracking cost."""

    nominal_tracking_tau: float = 1e6
    """Time constant for the nominal tracking cost."""
