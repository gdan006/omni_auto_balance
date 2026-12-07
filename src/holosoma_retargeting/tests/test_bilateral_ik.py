"""Regression for a frozen opposite-foot collision in sequential leg IK."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_leg_chain, balance_leg_chain10
from holosoma_retargeting.src.balance import BalanceSchedule, RobotBalanceKinematics
from holosoma_retargeting.src.balance_bilateral_ik import LegTask, solve_both_legs


@pytest.fixture
def two_legs():
    legs = []
    for side, lateral in (("left", 0.09), ("right", -0.09)):
        markers = "".join(
            f'<body name="{side}_foot_{i}" pos="{x} {y} 0"/>'
            for i, (x, y) in enumerate(((-0.04, -0.02), (-0.04, 0.02), (0.04, -0.02), (0.04, 0.02)))
        )
        legs.append(f"""<body name="{side}_hip" pos="0 {lateral} 0">
          <body pos="0 0 -0.1"><joint name="{side}_x" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.02" mass="0.1"/>
            <body pos="0 0 -0.3"><joint name="{side}_y" type="slide" axis="0 1 0"/>
              <geom type="sphere" size="0.02" mass="0.1"/>
              <body pos="0 0 -0.32"><joint name="{side}_z" type="slide" axis="0 0 1"/>
                <geom type="sphere" size="0.02" mass="0.1"/>{markers}
              </body>
            </body>
          </body>
        </body>""")
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody><body pos="0 0 0.72">
      <freejoint/><geom type="sphere" size="0.05" mass="1"/>{"".join(legs)}
      <body name="arm" pos="0 0.2 0.1"><joint/><geom type="sphere" size="0.02" mass="0.1"/></body>
      </body></worldbody></mujoco>""")
    q = model.qpos0.copy()
    q[-1] = 0.17
    ids = [np.array([model.body(f"{side}_foot_{i}").id for i in range(4)]) for side in ("left", "right")]
    r = SimpleNamespace(
        robot_model=model,
        q_a_indices=np.arange(model.nq),
        activate_joint_limits=True,
        q_a_lb=np.full(model.nq, -1.0),
        q_a_ub=np.full(model.nq, 1.0),
        balance=BalanceConfig(leg_stance_point_weight=0.1),
        step_size=0.2,
        penetration_tolerance=0.001,
        _compute_self_collision_constraints=lambda _: ({}, {}),
    )
    return r, q, ids


@pytest.mark.parametrize("stance_side", [0, 1])
@pytest.mark.parametrize("stance_weight", [0.0, 0.1])
def test_coupled_can_fix_opposite_foot_collision_without_relaxing_anchors(two_legs, stance_side, stance_weight):
    r, q, ids = two_legs
    model = r.robot_model
    stance_name = ("left", "right")[stance_side]
    z_index = int(model.jnt_qposadr[model.joint(f"{stance_name}_z").id])

    def collision(pose):
        # An exact linear signed distance: the stance foot must rise 0.619 mm,
        # inside the existing 1 mm anchor tolerance. Sequential swing-only IK
        # sees a constant violated row; bilateral IK has its own stance-z DOF.
        jac = np.zeros(model.nq)
        jac[z_index] = 1
        return {"stance_ground": jac}, {"stance_ground": float(pose[z_index] - 0.001619)}

    r._update_jacobians_and_phis_from_q = collision
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    tasks = []
    for side in (0, 1):
        chain = balance_leg_chain.identify_leg(model, ids[side], q)
        goal = data.xpos[ids[side]].copy()
        desired = data.xpos[chain.body_ids].copy()
        stance = side == stance_side
        if stance:
            desired[:, 0] += 0.05 * chain.weights  # Soft targets must not defeat the fixed sole.
        else:
            goal[:, 0] += 0.02
            desired[:, 0] += 0.02 * chain.weights
        tasks.append(LegTask(chain, ids[side], desired, goal, 3 if stance else 2, stance_weight if stance else 1.0))
    swing = 1 - stance_side
    with pytest.raises(RuntimeError, match="infeasible"):
        balance_leg_chain.solve_leg(r, q, ids[swing], tasks[swing].foot_goal, False, 56)
    result = solve_both_legs(r, q, tasks, 56)
    data.qpos[:] = result
    mujoco.mj_forward(model, data)
    for task in tasks:
        dim = task.foot_dimensions
        assert (
            np.abs(data.xpos[task.marker_ids, :dim] - task.foot_goal[:, :dim]).max()
            <= r.balance.contact_tolerance * 1.1
        )
    assert result[z_index] >= 0.000619 - 1e-7
    assert result[tasks[swing].chain.qpos_indices[0]] >= 0.019 - 1e-6
    _jac, phi = collision(result)
    assert phi["stance_ground"] >= -r.penetration_tolerance - 1e-7
    frozen = np.ones(model.nq, dtype=bool)
    frozen[np.concatenate([task.chain.qpos_indices for task in tasks])] = False
    np.testing.assert_array_equal(result[frozen], q[frozen])


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan")])
def test_invalid_soft_stance_point_weight(weight):
    with pytest.raises(ValueError, match="leg_stance_point_weight"):
        BalanceConfig(leg_stance_point_weight=weight)


def test_leg10_builds_one_two_leg_solve_with_soft_stance_points(two_legs, monkeypatch):
    r, q, ids = two_legs
    r._balance_kinematics = RobotBalanceKinematics(
        r.robot_model, [f"{side}_foot_{i}" for side in ("left", "right") for i in range(4)]
    )
    motion = np.tile(q, (20, 1))
    feet = r._balance_kinematics.trajectory(motion)[1]
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 0] = False
    sides = np.array([0] * 4 + [1] * 4)
    schedule = BalanceSchedule(feet, contacts, sides, r.balance)
    shifts = np.zeros((len(schedule.phases), 2))
    shifts[schedule.phase_ids[16, 0], 0] = 0.02
    targets = schedule.foot_targets(shifts)
    recorded = []

    def coupled(retargeter, pose, tasks, frame):
        recorded.append(tasks)
        assert frame == 6
        return pose.copy()

    def sequential(*args, **kwargs):
        pytest.fail("leg_chain_10 must never solve one leg at a time")

    monkeypatch.setattr(balance_leg_chain10, "solve_both_legs", coupled)
    monkeypatch.setattr(balance_leg_chain, "solve_leg", sequential)
    balance_leg_chain10.execute(r, 6, motion, targets, sides, schedule, shifts, np.array([True, True]))
    assert len(recorded) == 1
    swing, stance = recorded[0]
    assert swing.foot_dimensions == 2 and swing.point_weight == 1
    assert stance.foot_dimensions == 3 and stance.point_weight == 0.1
    np.testing.assert_array_equal(stance.foot_goal, feet[6, sides == 1])
    data = mujoco.MjData(r.robot_model)
    data.qpos[:] = q
    mujoco.mj_forward(r.robot_model, data)
    offsets = stance.desired_points - data.xpos[stance.chain.body_ids]
    np.testing.assert_array_equal(offsets[np.isin(stance.chain.body_ids, ids[1])], np.zeros((4, 3)))
    assert np.linalg.norm(offsets) > 0


@pytest.mark.parametrize("stance_side", [0, 1])
def test_unreachable_swing_target_returns_closest_joint_limited_pose(two_legs, stance_side):
    r, q, ids = two_legs
    r._update_jacobians_and_phis_from_q = lambda _: ({}, {})
    data = mujoco.MjData(r.robot_model)
    data.qpos[:] = q
    mujoco.mj_forward(r.robot_model, data)
    tasks = []
    for side in (0, 1):
        chain = balance_leg_chain.identify_leg(r.robot_model, ids[side], q)
        goal = data.xpos[ids[side]].copy()
        stance = side == stance_side
        if not stance:
            goal[:, 0] += 0.5
            r.q_a_ub[chain.qpos_indices[0]] = 0.03
        tasks.append(
            LegTask(
                chain, ids[side], data.xpos[chain.body_ids].copy(), goal, 3 if stance else 2, 0.1 if stance else 1.0
            )
        )
    result = solve_both_legs(r, q, tasks, 6)
    swing_x = tasks[1 - stance_side].chain.qpos_indices[0]
    assert 0.0298 <= result[swing_x] <= 0.030001
    data.qpos[:] = result
    mujoco.mj_forward(r.robot_model, data)
    support = tasks[stance_side]
    assert np.abs(data.xpos[support.marker_ids] - support.foot_goal).max() <= r.balance.contact_tolerance * 1.1
    assert np.abs(data.xpos[ids[1 - stance_side], 0] - tasks[1 - stance_side].foot_goal[:, 0]).max() > 0.46


def test_unreachable_stance_anchor_is_still_infeasible(two_legs):
    r, q, ids = two_legs
    r._update_jacobians_and_phis_from_q = lambda _: ({}, {})
    data = mujoco.MjData(r.robot_model)
    data.qpos[:] = q
    mujoco.mj_forward(r.robot_model, data)
    tasks = []
    for side in (0, 1):
        chain = balance_leg_chain.identify_leg(r.robot_model, ids[side], q)
        goal = data.xpos[ids[side]].copy()
        if side == 0:
            goal[:, 0] += 0.5
            r.q_a_ub[chain.qpos_indices[0]] = 0.03
        tasks.append(LegTask(chain, ids[side], data.xpos[chain.body_ids].copy(), goal, 3 if side == 0 else 2, 0.1))
    with pytest.raises(RuntimeError, match="infeasible"):
        solve_both_legs(r, q, tasks, 6)


def test_leg10_accepts_swing_residual_while_validating_hard_stance(two_legs):
    r, q, ids = two_legs
    r._update_jacobians_and_phis_from_q = lambda _: ({}, {})
    r._balance_kinematics = RobotBalanceKinematics(
        r.robot_model, [f"{side}_foot_{i}" for side in ("left", "right") for i in range(4)]
    )
    motion = np.tile(q, (20, 1))
    feet = r._balance_kinematics.trajectory(motion)[1]
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 0] = False
    sides = np.array([0] * 4 + [1] * 4)
    schedule = BalanceSchedule(feet, contacts, sides, r.balance)
    shifts = np.zeros((len(schedule.phases), 2))
    shifts[schedule.phase_ids[16, 0], 0] = 0.02
    targets = schedule.foot_targets(shifts)
    chain = balance_leg_chain.identify_leg(r.robot_model, ids[0], q)
    r.q_a_lb[chain.qpos_indices[0]] = r.q_a_ub[chain.qpos_indices[0]] = 0.0
    pose, _com, actual, error = balance_leg_chain10.execute(
        r, 6, motion, targets, sides, schedule, shifts, np.array([True, True])
    )
    assert error <= r.balance.contact_tolerance * 1.1
    assert np.abs(actual[sides == 0, 0] - targets[6, sides == 0, 0]).max() > r.balance.contact_tolerance
    np.testing.assert_array_equal(pose[:7], q[:7])
