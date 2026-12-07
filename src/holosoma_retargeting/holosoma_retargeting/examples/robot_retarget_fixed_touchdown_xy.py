"""Original Omni -> unchanged foot search -> achieved touchdown XY equality anchors."""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.examples.robot_retarget_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import run
from holosoma_retargeting.src.balance_fixed_touchdown_xy import FixedTouchdownXYRetargeter


if __name__ == '__main__':
    cfg = tyro.cli(OmniHeight10mmMultiSeedRetargetingConfig)
    run(cfg, balance_retargeter_class=partial(FixedTouchdownXYRetargeter, anchor_config=cfg.anchor,
                                             contact_velocity=cfg.contact_velocity,
                                             adaptive_contact=cfg.adaptive_contact, omni_height=cfg.omni_height))
