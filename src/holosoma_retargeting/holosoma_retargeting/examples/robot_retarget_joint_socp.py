"""Opt-in joint current-frame Omni IK and future-foot SOCP; old runners unchanged."""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.src.balance_coupled_socp import CoupledInteractionMeshRetargeter


def run(cfg):
    cfg.retargeter = replace(
        cfg.retargeter,
        balance=replace(
            cfg.retargeter.balance,
            enable=True,
            placement_optimizer="socp",
            ik_target_mode="source_mesh",
            touchdown_predictor="vhip",
            touchdown_ik_timing="leg_chain_10",
            preview_source="human",
            fail_on_nonconvergence=False,
            max_iterations=min(10, cfg.retargeter.balance.max_iterations),
        ),
    )
    # Class substitution is local to this process. Restore even on exceptions.
    original = robot_retarget.InteractionMeshRetargeter
    robot_retarget.InteractionMeshRetargeter = CoupledInteractionMeshRetargeter
    try:
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = original


if __name__ == "__main__":
    run(tyro.cli(RetargetingConfig))
