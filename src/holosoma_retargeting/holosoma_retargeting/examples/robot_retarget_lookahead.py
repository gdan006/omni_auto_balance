"""Run the lookahead touchdown method with the existing retargeting CLI."""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples.robot_retarget import main

if __name__ == "__main__":
    cfg = tyro.cli(RetargetingConfig)
    balance = replace(
        cfg.retargeter.balance, enable=True, ik_target_mode="source_mesh", touchdown_predictor="lookahead",
    )
    cfg.retargeter = replace(cfg.retargeter, balance=balance)
    main(cfg)
