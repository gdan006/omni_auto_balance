"""Original Omni contacts + 1 mm sole-height filter -> SOCP -> adaptive IK."""

import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.examples.robot_retarget_persistent_anchors import PersistentAnchorRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import run
from holosoma_retargeting.src.balance_adaptive_contact import AdaptiveContactConfig
from holosoma_retargeting.src.balance_contact_velocity import ContactVelocityConfig
from holosoma_retargeting.src.balance_omni_height_1mm import OmniHeight1mmConfig, OmniHeight1mmRetargeter


@dataclass
class OmniHeight1mmRetargetingConfig(PersistentAnchorRetargetingConfig):
    contact_velocity: ContactVelocityConfig = field(default_factory=ContactVelocityConfig)
    adaptive_contact: AdaptiveContactConfig = field(default_factory=AdaptiveContactConfig)
    omni_height: OmniHeight1mmConfig = field(default_factory=OmniHeight1mmConfig)


if __name__ == "__main__":
    cfg = tyro.cli(OmniHeight1mmRetargetingConfig)
    run(cfg, balance_retargeter_class=partial(OmniHeight1mmRetargeter, anchor_config=cfg.anchor,
                                             contact_velocity=cfg.contact_velocity,
                                             adaptive_contact=cfg.adaptive_contact, omni_height=cfg.omni_height))
