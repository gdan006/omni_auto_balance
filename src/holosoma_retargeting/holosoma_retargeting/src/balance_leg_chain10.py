"""Ten-frame swing correction with smaller soft stance-point targets and a fixed sole."""

import mujoco
import numpy as np

from holosoma_retargeting.src import balance_leg_chain as leg
from holosoma_retargeting.src.balance_bilateral_ik import LegTask, solve_both_legs
from holosoma_retargeting.src.balance_late_touchdown import next_touchdown

LEAD_FRAMES = 10


def search_window(schedule, frame, window):
    return leg.search_window(schedule, frame, window)


def execution_sides(schedule, planned, frame):
    tracking = leg.execution_sides(schedule, planned, frame, lead_frames=LEAD_FRAMES)
    upcoming = next_touchdown(schedule, frame)
    if upcoming is not None:
        touchdown, index = upcoming
        side = schedule.phases[index].side
        if touchdown - frame <= LEAD_FRAMES and not schedule.contacts[frame, side] and planned[index]:
            # During swing correction, also fit the stance interior points,
            # while keeping all stance-foot marker XYZ anchors fixed.
            tracking |= schedule.contacts[frame]
    return tracking


def candidate_template(schedule, frame, phase_index, targets, nominal_feet, actual_feet):  # noqa: PLR0917
    return leg.candidate_template(
        schedule, frame, phase_index, targets, nominal_feet, actual_feet, lead_frames=LEAD_FRAMES
    )


def point_offsets(chain, marker_ids, delta_xy, *, stance, stance_ratio):
    """Targets only: swing grows toward sole, stance is small and zero at sole/hip."""
    if stance:
        u = np.sqrt(chain.weights)
        profile = stance_ratio * 4 * u * (1 - u)
        profile[np.isin(chain.body_ids, marker_ids)] = 0.0
    else:
        profile = chain.weights.copy()
    offsets = np.zeros((len(chain.body_ids), 3))
    offsets[:, :2] = profile[:, None] * np.asarray(delta_xy)
    return offsets


def execute(r, frame, motion, targets, sides, schedule, shifts, tracking_sides, *, landing_sides=None):  # noqa: PLR0917
    landing_sides = np.zeros(2, dtype=bool) if landing_sides is None else np.asarray(landing_sides, dtype=bool)
    pose = motion[frame].copy()
    _, actual = r._balance_kinematics.forward(pose)
    upcoming = next_touchdown(schedule, frame)
    swing_side, step = None, np.zeros(2)
    if upcoming is not None:
        touchdown, index = upcoming
        side = schedule.phases[index].side
        if not schedule.contacts[frame, side] and tracking_sides[side]:
            swing_side = side
            markers = sides == side
            final = schedule.phases[index].points[:, :2].mean(axis=0) + shifts[index]
            step = (final - actual[markers, :2].mean(axis=0)) / max(1, touchdown - frame)
    data = mujoco.MjData(r.robot_model)
    data.qpos[:] = pose
    mujoco.mj_forward(r.robot_model, data)
    tasks = []
    for side in (0, 1):
        markers = sides == side
        stance = bool(schedule.contacts[frame, side])
        marker_ids = np.asarray(r._balance_kinematics.foot_ids)[markers]
        chain = leg.identify_leg(r.robot_model, marker_ids, pose)
        if landing_sides[side]:
            # New contact: optimize achievable XY while keeping the requested
            # landing Z hard. Latch actual FK only after the landing is accepted.
            goal = targets[frame, markers].copy()
            dimensions = 2
        elif stance:
            goal = targets[frame, markers].copy()
            dimensions = 3
        elif side == swing_side:
            goal = actual[markers].copy()
            goal[:, :2] += step
            dimensions = 2
        else:
            goal = actual[markers].copy()
            dimensions = 0
        offsets = point_offsets(chain, marker_ids, step, stance=stance, stance_ratio=r.balance.leg_stance_shift_ratio)
        desired = data.xpos[chain.body_ids].copy() + offsets
        tasks.append(
            LegTask(
                chain,
                marker_ids,
                desired,
                goal,
                dimensions,
                r.balance.leg_stance_point_weight if stance else 1.0,
                hard_landing_z=bool(landing_sides[side]),
            )
        )
    # One simultaneous solve: collision of either foot has variables from its
    # own leg, even while the other leg is also being corrected.
    pose = solve_both_legs(r, pose, tasks, frame)
    for task, side in zip(tasks, (0, 1)):
        if task.foot_dimensions:
            targets[frame, sides == side] = task.foot_goal
    com, feet = r._balance_kinematics.forward(pose)
    stance_markers = schedule.contacts[frame, sides] & ~landing_sides[sides]
    landing_markers = landing_sides[sides]
    error = max(
        np.max(np.abs(feet[stance_markers] - targets[frame, stance_markers]), initial=0),
        np.max(np.abs(feet[landing_markers, 2] - targets[frame, landing_markers, 2]), initial=0),
    )
    return pose, com, feet, float(error)
