"""Double-support 5 cm CoM inset in foot planning only; final IK unchanged."""
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tyro
from holosoma_retargeting.examples.robot_retarget_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import run
from holosoma_retargeting.src.balance_com_inset import CoMInsetConfig, CoMInsetRetargeter

@dataclass
class CoMInsetRetargetingConfig(OmniHeight10mmMultiSeedRetargetingConfig):
    com_inset: CoMInsetConfig = field(default_factory=CoMInsetConfig)

if __name__ == '__main__':
    cfg = tyro.cli(CoMInsetRetargetingConfig)
    run(cfg, balance_retargeter_class=partial(CoMInsetRetargeter,
        com_inset=cfg.com_inset, anchor_config=cfg.anchor,
        contact_velocity=cfg.contact_velocity, adaptive_contact=cfg.adaptive_contact,
        omni_height=cfg.omni_height))
