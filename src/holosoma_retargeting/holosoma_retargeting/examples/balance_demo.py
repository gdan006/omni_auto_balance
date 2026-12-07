"""Reproducible balance checks without downloading human-motion datasets.

``stepping`` exercises only the reduced-model planner. ``g1-standing`` runs
synthetic stationary keypoints through the real G1 retarget/refine/save pipeline.
Neither case is a full rigid-body dynamics or torque-feasibility simulation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

src_root = Path(__file__).resolve().parents[2]
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

from holosoma_retargeting.config_types.data_type import MotionDataConfig  # noqa: E402
from holosoma_retargeting.config_types.retargeter import BalanceConfig  # noqa: E402
from holosoma_retargeting.config_types.robot import RobotConfig  # noqa: E402
from holosoma_retargeting.config_types.task import TaskConfig  # noqa: E402
from holosoma_retargeting.examples.robot_retarget import create_task_constants  # noqa: E402
from holosoma_retargeting.src.balance import BalancePlanner, BalanceSchedule  # noqa: E402
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter  # noqa: E402


def stepping_preview(output: Path) -> None:
    """Show one XCoM-triggered candidate; this does not perform IK/ZMP acceptance."""
    from holosoma_retargeting.src.balance import motion_states  # noqa: PLC0415

    cfg = BalanceConfig()
    count = 12
    sole = np.array([[-0.06, -0.03, 0], [-0.06, 0.03, 0], [0.06, -0.03, 0], [0.06, 0.03, 0]])
    feet = np.tile(np.vstack([sole + [0, 0.09, 0], sole + [0, -0.09, 0]]), (count, 1, 1))
    contacts = np.ones((count, 2), dtype=bool)
    contacts[:4, 1] = False
    feet[:, 4:, 0] += (0.1 * np.minimum(np.arange(count) / 4, 1))[:, None]
    com = np.column_stack([0.3 * np.arange(count) / cfg.fps, np.full(count, 0.09), np.full(count, 0.7)])
    schedule = BalanceSchedule(feet, contacts, np.repeat([0, 1], 4), cfg)
    planner = BalancePlanner(schedule, cfg)
    velocity, xcom, zmp = motion_states(com, 1 / cfg.fps, com[:, 2])
    shifts = np.zeros((len(schedule.phases), 2))
    update = planner.propose(0, com, velocity, zmp, feet[0], shifts, schedule.foot_targets(shifts))
    if update is None:
        raise RuntimeError("Expected the demo's initial XCoM to trigger a next-step update")
    phase = schedule.phases[update.phase_index]
    print("Frame-wise candidate: XCoM -> touchdown prediction -> safe-region projection -> next foot XY")
    print(f"frame=0, touchdown={update.touchdown}")
    print("initial XCoM:", xcom[0])
    print("safe-region projection:", update.touchdown_projection)
    print("predicted XCoM at touchdown:", update.predicted_xcom)
    print("ideal foot XY:", update.ideal_position)
    print("nominal foot XY:", phase.points[:, :2].mean(axis=0))
    print("feasible candidate XY:", update.position)
    print("XY adjustment (cm):", 100 * update.shift)
    print("Candidate only; IK and reconstructed ZMP must still be checked.")
    np.savez(
        output,
        case="frame_touchdown_candidate_only",
        fps=cfg.fps,
        nominal_com=com,
        nominal_xcom=xcom,
        nominal_zmp=zmp,
        nominal_feet=feet,
        adjusted_feet=update.targets,
        contacts=schedule.contacts,
        safe_region_projection=update.touchdown_projection,
        ideal_shift=update.ideal_shift,
        support_margin=cfg.support_margin,
        predicted_xcom=update.predicted_xcom,
        foot_position=update.position,
    )
    print(f"Saved candidate arrays to {output}")


def g1_standing(output: Path) -> None:
    """Test whole-body integration using stationary keypoints generated from G1 FK."""
    package_root = Path(__file__).resolve().parents[1]
    constants = create_task_constants(
        RobotConfig(robot_type="g1", robot_urdf_file=str(package_root / "models/g1/g1_29dof.urdf")),
        MotionDataConfig(data_format="smplh", robot_type="g1"),
        TaskConfig(),
        "robot_only",
    )
    retargeter = InteractionMeshRetargeter(
        constants, None, balance=BalanceConfig(enable=True, horizon_frames=5, max_iterations=2)
    )
    q_init = retargeter.robot_model.qpos0.copy()
    q_init[2] = 0.8
    _, feet = retargeter._balance_kinematics.forward(q_init)
    q_init[2] += 0.005 - feet[:, 2].min()
    count = 6
    human = np.zeros((count, len(retargeter.demo_joints), 3))
    for name, link in retargeter.laplacian_match_links.items():
        position = retargeter._get_robot_link_positions(q_init, [link])[0]
        human[:, retargeter.demo_joints.index(name)] = position
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    objects = np.tile([0, 0, 0, 1, 0, 0, 0], (count, 1))
    contacts = [{"L_Toe": frame > 0, "R_Toe": frame > 0} for frame in range(count)]
    retargeter.retarget_motion(
        human, objects, objects, ground, ground, contacts, q_a_init=q_init, dest_res_path=str(output)
    )
    with np.load(output, allow_pickle=False) as result:
        print("Case: G1 standing with synthetic FK keypoints (not recorded human motion)")
        print(f"qpos shape: {result['qpos'].shape}")
        print(f"Converged: {bool(result['balance_converged'])}; sweeps: {int(result['balance_iterations'])}")
        for name, value in zip(result["balance_error_names"], result["balance_error_history"][-1]):
            print(f"  {name}: {value:.3e}")
        if not result["balance_converged"]:
            raise RuntimeError("G1 standing refinement failed")
    print(f"PASS. Robot motion and balance diagnostics saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("stepping", "g1-standing"), default="stepping")
    parser.add_argument(
        "--output", type=Path, help="Output .npz path; defaults to /tmp/holosoma-balance-demo/<case>.npz"
    )
    args = parser.parse_args()
    output = args.output or Path("/tmp/holosoma-balance-demo") / f"{args.case}.npz"
    if output.suffix != ".npz":
        parser.error("--output must have a .npz suffix")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.case == "stepping":
        stepping_preview(output)
    else:
        g1_standing(output)


if __name__ == "__main__":
    main()
