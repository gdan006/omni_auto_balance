"""Diagnostic angle-search replay on saved Omni: no nominal IK or final smoothing."""

import json
import logging
import sys
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import tyro

from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_smooth_legs import (
    SmoothLegRetargetingConfig,
    omni_leg_collision_config,
)
from holosoma_retargeting.src.balance import contact_mask, foot_side
from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterRetargeter
from holosoma_retargeting.src.balance_smooth_leg_trajectory import SmoothLegRetargeter
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter

LOGGER = logging.getLogger(__name__)


@dataclass
class QuickAngleConfig(SmoothLegRetargetingConfig):
    task_type: str = "robot_only"
    data_format: str = "lafan"
    task_name: str = "dance2_subject1_angles_2000"
    saved_omni: Path = Path("demo_results/g1/lafan_omni_original/dance2_subject1/dance2_subject1.npz")
    frames: int = 2000
    save_dir: Path | None = Path("demo_results/g1/angle_quick_test/dance2_subject1_angles_2000")
    prepare_only: bool = False


def load_saved_source(path, frames):
    if frames < 5:
        raise ValueError("Use at least five source frames")
    with np.load(path, allow_pickle=False) as saved:
        if "human_joints" not in saved or "qpos" not in saved or "fps" not in saved:
            raise ValueError("Saved Omni must contain qpos, preprocessed human_joints and fps")
        qpos = np.asarray(saved["qpos"][:frames], dtype=float).copy()
        human = np.asarray(saved["human_joints"][:frames], dtype=float).copy()
        fps = float(np.asarray(saved["fps"]).item())
        cost = float(np.asarray(saved["cost"]).item()) if "cost" in saved else np.nan
    if qpos.shape != (frames, 36) or human.shape != (frames, 22, 3):
        raise ValueError(f"Expected {frames} saved G1/LAFAN frames; got {qpos.shape}, {human.shape}")
    if not np.isfinite(qpos).all() or not np.isfinite(human).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Saved motion/fps contains invalid values")
    if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1, atol=1e-3):
        raise ValueError("Saved root quaternions are invalid")
    return qpos, human, fps, cost


class SavedOmniAngleTest(SmoothLegRetargeter):
    def retarget_motion(self, *args, initial_motion=None, **kwargs):
        if initial_motion is None:
            raise ValueError("Angle diagnostic requires an explicit saved Omni; nominal IK must not run")
        # Deliberate diagnostic bypass of SmoothLegRetargeter's cache rebuild.
        # Existing source frames remain reference data; every trial foot pose
        # still uses the ordinary constrained IK and nonlinear FK acceptance.
        return InteractionMeshRetargeter.retarget_motion(self, *args, initial_motion=initial_motion, **kwargs)

    def _refine_balance(self, motion, contexts, sequences, locked, nominal, original, **kwargs):
        del kwargs
        com, feet = self._balance_kinematics.trajectory(motion)
        metadata = dict(
            qpos_before_balance=motion.copy(), balance_com=com,
            balance_feet_before=feet.copy(), balance_feet_after=feet.copy(),
            balance_foot_targets=feet.copy(), balance_contacts=contact_mask(sequences),
            balance_foot_links=np.asarray(list(self.foot_links)),
            balance_foot_sides=np.asarray([foot_side(name) for name in self.foot_links]),
            balance_com_hull_events=np.array([], dtype=str),
            balance_converged=False,  # Saved untouched poses are not certified.
        )
        output, metadata = ForwardCenterRetargeter._refine_double_support(
            self, motion, metadata, contexts, sequences, locked, nominal, original,
        )
        events = [json.loads(value) for value in metadata["balance_com_hull_ds_events"]]
        angled = [attempt for event in events for attempt in event["attempts"] if abs(attempt["angle_deg"]) > 1e-8]
        LOGGER.info("ANGLE-QUICK: tested %d angled candidates; accepted %d", len(angled), sum(a["accepted"] for a in angled))
        metadata.update(
            balance_quick_test=True,
            balance_quick_test_scope="saved_omni_then_double_support_angle_search_only",
            balance_quick_test_untouched_frames_not_revalidated=True,
            balance_quick_test_angled_attempts=len(angled),
            balance_quick_test_angled_accepted=sum(a["accepted"] for a in angled),
            balance_validation_scope="diagnostic_only_not_full_pipeline_or_motion_safety_validation",
        )
        return output, metadata


def run(cfg):
    if cfg.robot != "g1" or cfg.data_format != "lafan" or cfg.task_type != "robot_only":
        raise ValueError("Quick angle diagnostic supports saved G1/LAFAN robot_only motion")
    if cfg.save_dir is None:
        raise ValueError("Specify a separate diagnostic save_dir")
    qpos, human, fps, cost = load_saved_source(cfg.saved_omni, cfg.frames)
    cfg.save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = cfg.save_dir / f"{cfg.task_name}_input_omni.npz"
    if cfg.saved_omni.resolve() in (checkpoint.resolve(), (cfg.save_dir / f"{cfg.task_name}.npz").resolve()):
        raise ValueError("Diagnostic output must not overwrite the original saved motion")
    np.savez_compressed(checkpoint, qpos=qpos, human_joints=human, fps=fps, cost=cost)
    print(f"Angle-only diagnostic: {cfg.frames} frames at {fps:g} Hz from {cfg.saved_omni}", flush=True)
    print("Skipping nominal IK, touchdown pass and final smoothing; untouched saved frames are not revalidated.", flush=True)
    if cfg.prepare_only:
        print(f"Prepared input: {checkpoint}; no retargeting run.")
        return
    cfg.resume_retargeted = checkpoint
    cfg.retargeter = omni_leg_collision_config(cfg.retargeter, cfg.robot)
    cfg.retargeter = replace(
        cfg.retargeter,
        balance=replace(cfg.retargeter.balance, enable=True, placement_optimizer="qp", ik_target_mode="source_mesh", fps=fps),
    )
    factory, loader, preprocessor = (
        robot_retarget.InteractionMeshRetargeter, robot_retarget.load_motion_data, robot_retarget.preprocess_motion_data
    )

    def load_source(*args, **kwargs):
        # These source joints have already been axis-converted, scaled and
        # floor-aligned by the original full-motion retargeting. Preserve that
        # alignment when cropping; do not normalize the cropped floor again.
        poses = np.tile([1., 0, 0, 0, 0, 0, 0], (len(human), 1))
        return human.copy(), poses, 1.0

    robot_retarget.load_motion_data = load_source
    robot_retarget.preprocess_motion_data = lambda joints, *args, **kwargs: joints.copy()
    robot_retarget.InteractionMeshRetargeter = partial(
        SavedOmniAngleTest, com_hull=cfg.com_hull, double_support=cfg.double_support,
        forward_center=cfg.forward_center, smooth_leg=cfg.smooth_leg,
    )
    try:
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory
        robot_retarget.load_motion_data = loader
        robot_retarget.preprocess_motion_data = preprocessor


if __name__ == "__main__":
    run(tyro.cli(QuickAngleConfig))
