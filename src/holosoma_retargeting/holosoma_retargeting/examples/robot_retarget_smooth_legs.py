"""Forward foot plans -> quintic XY correction paths -> final source/whole-leg Omni IK."""

import logging
import os
import sys
import tempfile
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import tyro

from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_forward_center import ForwardCenterRetargetingConfig
from holosoma_retargeting.src.balance_smooth_leg_trajectory import SmoothLegConfig, SmoothLegRetargeter
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage

LOGGER = logging.getLogger(__name__)


def omni_leg_collision_config(config, robot):
    """Enable Omni's existing self-collision constraints between the two legs."""
    if robot not in ("g1", "r1"):
        raise ValueError("Automatic leg collision pairs currently support G1 and R1 only")
    segments = ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link", "ankle_pitch_link", "ankle_roll_link")
    pairs = list(config.self_collision.pairs)
    seen = {frozenset(pair) for pair in pairs}
    for left in segments:
        for right in segments:
            pair = (f"left_{left}", f"right_{right}")
            if frozenset(pair) not in seen:
                pairs.append(pair)
                seen.add(frozenset(pair))
    return replace(config, self_collision=replace(config.self_collision, enable=True, pairs=pairs, windows=None))


@dataclass
class SmoothLegRetargetingConfig(ForwardCenterRetargetingConfig):
    smooth_leg: SmoothLegConfig = field(default_factory=SmoothLegConfig)


def mark_original_checkpoint(path, fps, *, original_omni_stage=True, nominal_stage_name="OriginalOmniStage"):
    """Tag provenance and source rate without modifying any nominal poses."""
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key].copy() for key in saved.files}
    values.update(fps=float(fps), original_omni_stage=original_omni_stage, nominal_balance_enabled=False,
                  nominal_stage_name=nominal_stage_name)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, **values)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(cfg, *, balance_retargeter_class=SmoothLegRetargeter, nominal_retargeter_class=OriginalOmniStage):
    if cfg.task_type != "robot_only":
        raise ValueError("Smooth leg prototype supports robot_only")
    output = Path(cfg.save_dir) if cfg.save_dir is not None else Path(
        robot_retarget.DEFAULT_SAVE_DIRS[cfg.task_type].format(robot=cfg.robot)
    )
    original_retargeter = cfg.retargeter
    balance_retargeter = original_retargeter
    if cfg.smooth_leg.avoid_leg_self_collision:
        balance_retargeter = omni_leg_collision_config(balance_retargeter, cfg.robot)
    balance_retargeter = replace(
        balance_retargeter,
        balance=replace(
            balance_retargeter.balance,
            enable=True,
            placement_optimizer="qp",
            ik_target_mode="source_mesh",
        ),
    )
    factory = robot_retarget.InteractionMeshRetargeter
    try:
        checkpoint = cfg.resume_retargeted
        if checkpoint is None:
            nominal_dir = output / "omni_original"
            nominal_cfg = replace(
                cfg, save_dir=nominal_dir, resume_retargeted=None,
                retargeter=replace(
                    original_retargeter, balance=replace(original_retargeter.balance, enable=False)
                ),
            )
            LOGGER.info("STAGE 1/2: nominal Omni; balance disabled; stage=%s", nominal_retargeter_class)
            robot_retarget.InteractionMeshRetargeter = nominal_retargeter_class
            robot_retarget.main(nominal_cfg)
            checkpoint = nominal_dir / f"{cfg.task_name}.npz"
            nominal_class = getattr(nominal_retargeter_class, "func", nominal_retargeter_class)
            mark_original_checkpoint(checkpoint, original_retargeter.balance.fps,
                                     original_omni_stage=nominal_class is OriginalOmniStage,
                                     nominal_stage_name=nominal_class.__name__)
            LOGGER.info("Nominal Omni checkpoint saved: %s", checkpoint)
        else:
            LOGGER.info("STAGE 1/2: reusing explicitly supplied nominal motion: %s", checkpoint)
        balance_cfg = replace(
            cfg, save_dir=output, resume_retargeted=checkpoint, retargeter=balance_retargeter,
        )
        LOGGER.info("STAGE 2/2: balance/angled foot search/smooth IK on the saved Omni checkpoint")
        checkpoint_options = {}
        checkpoint_loader = getattr(nominal_retargeter_class, 'balance_checkpoint_options', None)
        if checkpoint_loader is not None:
            checkpoint_options = checkpoint_loader(checkpoint)
        robot_retarget.InteractionMeshRetargeter = partial(
            balance_retargeter_class, com_hull=cfg.com_hull, double_support=cfg.double_support,
            forward_center=cfg.forward_center, smooth_leg=cfg.smooth_leg,
            **checkpoint_options,
        )
        robot_retarget.main(balance_cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory


if __name__ == "__main__":
    run(tyro.cli(SmoothLegRetargetingConfig))
