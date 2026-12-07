"""Read-only FK recheck of a saved rejected pose; no retarget, planner, or IK solve."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_omni_height import OmniHeightRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import omni_leg_collision_config
from holosoma_retargeting.src.balance import BalanceTarget
from holosoma_retargeting.src.balance_omni_height import OmniHeightRetargeter
from holosoma_retargeting.src.balance_source_offsets import source_anchor_error
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("failed_npz", type=Path)
    parser.add_argument("--nominal-npz", type=Path)
    args = parser.parse_args()
    nominal_path = args.nominal_npz or args.failed_npz.with_name(
        args.failed_npz.name.replace("_balance_failed.npz", "_before_balance.npz"))
    with np.load(args.failed_npz, allow_pickle=False) as saved:
        frame = int(saved["failure_frame"])
        pose = saved["failed_ik_pose"].copy()
        prefix = saved["qpos"].copy()
        previous = prefix[-1].copy()
        phase_starts = saved["balance_anchor_phase_starts"][-1].copy()
        goals = saved["failed_foot_target"].copy()
        hard = saved["failed_hard_sides"].astype(bool)
        fps = float(saved["fps"])
    if not np.isfinite(pose).all():
        raise ValueError("No numeric IK pose was saved; FK-only recheck is unavailable")
    with np.load(nominal_path, allow_pickle=False) as saved:
        nominal = saved["qpos"].copy()

    # Match the supplied G1/LAFAN script. Custom robot/collision settings need
    # their corresponding model/config rather than this default diagnostic.
    cfg = OmniHeightRetargetingConfig(task_type="robot_only", data_format="lafan")
    cfg.motion_data_config = MotionDataConfig(data_format="lafan", robot_type="g1")
    rc = omni_leg_collision_config(cfg.retargeter, "g1")
    rc = replace(rc, balance=replace(rc.balance, enable=True, fps=fps))
    constants = robot_retarget.create_task_constants(
        cfg.robot_config, cfg.motion_data_config, cfg.task_config, "robot_only")
    r = OmniHeightRetargeter(
        **robot_retarget.build_retargeter_kwargs_from_config(rc, constants, None, "robot_only"),
        com_hull=cfg.com_hull, double_support=cfg.double_support,
        forward_center=cfg.forward_center, smooth_leg=cfg.smooth_leg,
        anchor_config=cfg.anchor, contact_velocity=cfg.contact_velocity, omni_height=cfg.omni_height,
    )
    old_score = InteractionMeshRetargeter._configuration_kinematic_violation(r, pose, frame)
    old_residuals = dict(r._last_kinematic_residuals)
    new_score = r._configuration_kinematic_violation(pose, frame)
    new_residuals = dict(r._last_kinematic_residuals)
    r._rate_baseline = nominal
    r._rate_nominal_feet = np.zeros((len(nominal), len(r._rate_sides), 3))
    _, r._rate_nominal_feet[max(0, frame - 1):frame + 1] = r._balance_kinematics.trajectory(
        nominal[max(0, frame - 1):frame + 1])
    r._execution_hard = hard
    r._execution_ground_markers = []
    for side in np.flatnonzero(hard):
        start = int(phase_starts[side])
        if not 0 <= start < len(prefix):
            raise ValueError(f"Missing accepted phase anchor for side {side}")
        _, anchor_feet = r._balance_kinematics.forward(prefix[start])
        mask = r._rate_sides == side
        marker = np.flatnonzero(mask)[np.argmin(np.abs(
            anchor_feet[mask, 2] - r._balance_kinematics.marker_heights[mask] - r.balance.ground_height))]
        r._execution_ground_markers.append(int(marker))
    r._rate_active = True
    extra = r._additional_pose_violation(pose, previous, frame)
    _, feet = r._balance_kinematics.forward(pose)
    target = BalanceTarget(None, goals, hard, fixed_stance_center=True, stance_center_xy_only=True)
    anchor = source_anchor_error(feet, r._rate_sides, target)
    accepted = new_score <= 1e-6 and extra == 0 and anchor <= r.balance.contact_tolerance * 1.1
    print(json.dumps(dict(
        frame=frame, mode="FK_only_no_IK_no_retarget", physical_residuals_before=old_residuals,
        physical_residuals_after=new_residuals, old_physical_check_passed=bool(old_score <= 1e-6),
        additional_anchor_rate_violation=float(extra), anchor_error_m=float(anchor),
        rate_residuals=r._rate_errors(pose, previous, frame),
        saved_pose_accepted_after_change=bool(accepted),
    ), indent=2))


if __name__ == "__main__":
    main()
