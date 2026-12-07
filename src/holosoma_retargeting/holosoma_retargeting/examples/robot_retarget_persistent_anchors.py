"""Separate variant: phase-locked foot centres from touchdown through liftoff."""

import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.examples.robot_retarget_smooth_legs import SmoothLegRetargetingConfig, run
from holosoma_retargeting.src.balance_persistent_anchors import PersistentAnchorConfig, PersistentAnchorRetargeter


@dataclass
class PersistentAnchorRetargetingConfig(SmoothLegRetargetingConfig):
    anchor: PersistentAnchorConfig = field(default_factory=PersistentAnchorConfig)


if __name__ == "__main__":
    cfg = tyro.cli(PersistentAnchorRetargetingConfig)
    run(cfg, balance_retargeter_class=partial(PersistentAnchorRetargeter, anchor_config=cfg.anchor))
