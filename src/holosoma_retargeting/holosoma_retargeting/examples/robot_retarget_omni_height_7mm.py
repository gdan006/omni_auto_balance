"""Original Omni contacts + 7 mm sole-height filter -> SOCP -> adaptive IK."""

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
from holosoma_retargeting.src.balance_omni_height_7mm import OmniHeight7mmConfig, OmniHeight7mmRetargeter


@dataclass
class OmniHeight7mmRetargetingConfig(PersistentAnchorRetargetingConfig):
    contact_velocity: ContactVelocityConfig = field(default_factory=ContactVelocityConfig)
    adaptive_contact: AdaptiveContactConfig = field(default_factory=AdaptiveContactConfig)
    omni_height: OmniHeight7mmConfig = field(default_factory=OmniHeight7mmConfig)


if __name__ == "__main__":
    cfg = tyro.cli(OmniHeight7mmRetargetingConfig)
    run(cfg, balance_retargeter_class=partial(OmniHeight7mmRetargeter, anchor_config=cfg.anchor,
                                             contact_velocity=cfg.contact_velocity,
                                             adaptive_contact=cfg.adaptive_contact, omni_height=cfg.omni_height))
