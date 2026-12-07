"""Opt-in nominal retarget, then touchdown CoM/hull foot-placement correction."""

import sys
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.src.balance_com_hull import CoMHullConfig, CoMHullRetargeter


@dataclass
class CoMHullRetargetingConfig(RetargetingConfig):
    com_hull: CoMHullConfig = field(default_factory=CoMHullConfig)


def run(cfg):
    if cfg.task_type != "robot_only":
        raise ValueError("The CoM hull prototype currently supports robot_only")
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
    robot_retarget.InteractionMeshRetargeter = partial(CoMHullRetargeter, com_hull=cfg.com_hull)
    try:
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory


if __name__ == "__main__":
    run(tyro.cli(CoMHullRetargetingConfig))
