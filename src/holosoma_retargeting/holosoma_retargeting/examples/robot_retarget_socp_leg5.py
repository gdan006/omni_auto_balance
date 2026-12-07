"""Separate version: SOCP search, graded leg-only IK from touchdown-5."""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples.robot_retarget import main

if __name__ == "__main__":
    cfg = tyro.cli(RetargetingConfig)
    cfg.retargeter = replace(
        cfg.retargeter,
        balance=replace(
            cfg.retargeter.balance,
            enable=True,
            placement_optimizer="socp",
            ik_target_mode="source_mesh",
            touchdown_predictor="vhip",
            touchdown_ik_timing="leg_chain_5",
            fail_on_nonconvergence=False,
        ),
    )
    main(cfg)
