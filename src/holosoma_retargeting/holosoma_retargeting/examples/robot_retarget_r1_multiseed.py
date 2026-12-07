"""Original Omni contacts + 10 mm sole-height filter -> SOCP -> independent 10-iteration IK per seed."""

import sys
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.examples.robot_retarget_persistent_anchors import PersistentAnchorRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import run
from holosoma_retargeting.src.balance_adaptive_contact import AdaptiveContactConfig
from holosoma_retargeting.src.balance_contact_velocity import ContactVelocityConfig
from holosoma_retargeting.src.balance_omni_height_10mm import OmniHeight10mmConfig
from holosoma_retargeting.src.r1_robot_tracking_points import R1RobotPointNominalStage, R1RobotPointBalanceRetargeter


@dataclass
class OmniHeight10mmMultiSeedRetargetingConfig(PersistentAnchorRetargetingConfig):
    contact_velocity: ContactVelocityConfig = field(default_factory=ContactVelocityConfig)
    adaptive_contact: AdaptiveContactConfig = field(default_factory=AdaptiveContactConfig)
    omni_height: OmniHeight10mmConfig = field(default_factory=OmniHeight10mmConfig)


def apply_r1_toe_targets(cfg):
    """Use R1/LAFAN's SMPLH-equivalent tracking registry, preserving custom mappings.

    Keep the function name for existing launchers; pelvis/shoulder/wrist/toe
    correspondences now all come from the R1-specific registry.
    """
    if cfg.robot != "r1":
        raise ValueError("Use --robot r1 for the R1 runner")
    if cfg.data_format == "lafan":
        motion = replace(cfg.motion_data_config, data_format="lafan", robot_type="r1")
        mapping = dict(motion.resolved_joints_mapping)
        if motion.joints_mapping is None:
            mapping.update(LeftToeBase="left_toe_target", RightToeBase="right_toe_target")
        cfg = replace(cfg, motion_data_config=replace(motion, joints_mapping=mapping))
    return cfg


if __name__ == "__main__":
    cfg = apply_r1_toe_targets(tyro.cli(OmniHeight10mmMultiSeedRetargetingConfig))
    run(cfg, balance_retargeter_class=partial(R1RobotPointBalanceRetargeter, anchor_config=cfg.anchor,
                                             contact_velocity=cfg.contact_velocity,
                                             adaptive_contact=cfg.adaptive_contact, omni_height=cfg.omni_height),
        nominal_retargeter_class=R1RobotPointNominalStage)
