"""Opt-in forward-ray double-support foot search with a hull-centroid objective."""

import sys
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_com_hull_double_support import DoubleSupportRetargetingConfig
from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterConfig, ForwardCenterRetargeter


@dataclass
class ForwardCenterRetargetingConfig(DoubleSupportRetargetingConfig):
    forward_center: ForwardCenterConfig = field(default_factory=ForwardCenterConfig)


def run(cfg):
    if cfg.task_type != "robot_only":
        raise ValueError("Forward-center prototype supports robot_only")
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
        ForwardCenterRetargeter,
        com_hull=cfg.com_hull,
        double_support=cfg.double_support,
        forward_center=cfg.forward_center,
    )
    try:
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory


if __name__ == "__main__":
    run(tyro.cli(ForwardCenterRetargetingConfig))
