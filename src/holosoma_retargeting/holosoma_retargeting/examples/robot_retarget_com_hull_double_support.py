"""Separate CoM hull variant with alternating current double-support foot correction."""

import sys
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_com_hull import CoMHullRetargetingConfig
from holosoma_retargeting.src.balance_com_hull_double_support import CoMHullDoubleSupportRetargeter, DoubleSupportConfig


@dataclass
class DoubleSupportRetargetingConfig(CoMHullRetargetingConfig):
    double_support: DoubleSupportConfig = field(default_factory=DoubleSupportConfig)


def run(cfg):
    if cfg.task_type != "robot_only":
        raise ValueError("The double-support CoM hull prototype supports robot_only")
    cfg.retargeter = replace(
        cfg.retargeter,
        balance=replace(
            cfg.retargeter.balance,
            enable=True,
            placement_optimizer="qp",
            ik_target_mode="source_mesh",
        ),
    )
    factory = robot_retarget.InteractionMeshRetargeter
    robot_retarget.InteractionMeshRetargeter = partial(
        CoMHullDoubleSupportRetargeter,
        com_hull=cfg.com_hull,
        double_support=cfg.double_support,
    )
    try:
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory


if __name__ == "__main__":
    run(tyro.cli(DoubleSupportRetargetingConfig))
