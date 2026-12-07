"""Real contact hull dimensions, SQP derivatives and Omni collision configuration."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import cvxpy as cp
import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import RetargeterConfig, SelfCollisionConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import omni_leg_collision_config
from holosoma_retargeting.src.balance_smooth_leg_trajectory import SmoothLegConfig
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.support_hull_constraints import (
    contact_sides,
    hull_length,
    hull_length_constraints,
    hull_length_violation,
)


def test_all_cross_leg_pairs_are_enabled_without_disabling_omni_constraints():
    custom = ("left_elbow_link", "left_knee_link")
    cfg = RetargeterConfig(self_collision=SelfCollisionConfig(pairs=[custom], windows=[(10, 20)], tolerance=0.015))
    result = omni_leg_collision_config(cfg, "g1")
    assert result.activate_joint_limits and result.activate_obj_non_penetration and result.activate_foot_sticking
    assert result.self_collision.enable and result.self_collision.windows is None
    assert result.self_collision.tolerance == 0.015
    assert len(result.self_collision.pairs) == 37 and custom in result.self_collision.pairs
    assert result == omni_leg_collision_config(result, "g1")
    assert cfg.self_collision.enable is False  # Original config remains untouched.


def test_length_is_rotation_invariant_and_does_not_require_five_cm_width():
    points = np.array([[-.06, -.01], [.06, -.01], [.06, .01], [-.06, .01]])
    length, _, _ = hull_length(points)
    assert np.ptp(points[:, 1]) < .05 and hull_length_violation(points, .1) == 0
    angle = .83
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert hull_length(points @ rotation.T + [2, 3])[0] == pytest.approx(length)


def test_minimum_length_does_not_add_virtual_padding():
    points = np.array([[-.03, -.01], [.03, -.01], [.03, .01], [-.03, .01]])
    before = points.copy()
    assert hull_length_violation(points, .1) > .03
    np.testing.assert_array_equal(points, before)


def test_socp_length_increment_has_no_artificial_width_constraint():
    points = np.array([[-.03, -.01], [.03, -.01], [.03, .01], [-.03, .01]])
    jacobians = np.zeros((4, 2, 1))
    jacobians[:, 0, 0] = [-1, 1, 1, -1]
    delta = cp.Variable(1)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(delta)),
                         hull_length_constraints(points, jacobians, delta, .1) + [cp.SOC(.1, delta)])
    problem.solve(solver=cp.CLARABEL)
    actual = points + jacobians[:, :, 0] * delta.value[0]
    assert problem.status == cp.OPTIMAL
    assert hull_length_violation(actual, .1) < 1e-7
    assert np.ptp(actual[:, 1]) == pytest.approx(.02)


def test_single_foot_is_measured_without_the_airborne_foot():
    contacts = contact_sides({"LeftToeBase": True, "RightToeBase": False})
    np.testing.assert_array_equal(contacts, [True, False])
    stance = np.array([[-.03, -.01], [.03, -.01], [.03, .01], [-.03, .01]])
    airborne = stance + [0, 1]
    assert hull_length_violation(stance, .1) > .03
    assert hull_length_violation(np.vstack([stance, airborne]), .1) == 0
    assert not contact_sides({"L_Toe": False, "R_Toe": False}).any()


def test_default_hull_limits_and_validation():
    cfg = SmoothLegConfig()
    assert cfg.minimum_support_length == .1
    with pytest.raises(ValueError):
        replace(cfg, minimum_support_length=-.1)


def test_actual_omni_socp_separates_legs_when_source_targets_overlap(tmp_path):
    from holosoma_retargeting.src.utils import calculate_laplacian_matrix

    path = tmp_path / "robot.xml"
    path.write_text(
        '<mujoco><compiler angle="radian"/><worldbody><geom name="ground" type="plane" size="2 2 .1"/>'
        '<body name="pelvis" pos="0 0 .7"><freejoint/><geom name="torso" type="sphere" size=".03" mass="1"/>'
        '<body name="left_leg" pos="0 .1 -.3"><joint name="left_slide" type="slide" axis="0 1 0" range="-.3 .3"/>'
        '<geom name="left_leg" type="sphere" size=".04" mass=".1"/></body>'
        '<body name="right_leg" pos="0 -.1 -.3"><joint name="right_slide" type="slide" axis="0 1 0" range="-.3 .3"/>'
        '<geom name="right_leg" type="sphere" size=".04" mass=".1"/></body>'
        '</body></worldbody></mujoco>'
    )
    mapping = {"pelvis": "pelvis", "L_Toe": "left_leg", "R_Toe": "right_leg"}
    constants = SimpleNamespace(
        ROBOT_URDF_FILE=str(path.with_suffix(".urdf")), OBJECT_NAME="ground", ROBOT_DOF=2,
        FOOT_STICKING_LINKS=["left_leg", "right_leg"], DEMO_JOINTS=list(mapping), JOINTS_MAPPING=mapping,
        MANUAL_LB={}, MANUAL_UB={}, MANUAL_COST={}, NOMINAL_TRACKING_INDICES=[],
    )
    distances = []
    for enabled, margin in [(False, 0.0), (True, 0.0), (True, .0015)]:
        r = InteractionMeshRetargeter(constants, None, smooth_weight=0,
                                     self_collision=SelfCollisionConfig(enable=enabled, pairs=[("left_leg", "right_leg")]))
        q = r.robot_model.qpos0.copy()
        if margin:
            geom_a, geom_b = r._self_collision_geom_pairs[0]
            r.solve_single_iteration = partial(
                r.solve_single_iteration,
                constraint_margins={("self_collision", ("self", geom_a, geom_b)): margin},
            )
        ground = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, -.5, 0], [.5, .5, 0]])
        vertices = np.vstack([r._get_robot_link_positions(q, list(mapping.values())), ground])
        desired = vertices.copy()
        desired[1:3, 1] = 0  # Both legs would occupy the same location.
        adjacency = [[j for j in range(len(vertices)) if j != i] for i in range(len(vertices))]
        laplacian = calculate_laplacian_matrix(vertices, adjacency) @ desired
        pose, _ = r.iterate(q_locked=q, q_n=q.copy(), q_t_last=q,
                            target_laplacian=laplacian, adj_list=adjacency, obj_pts_local=ground,
                            foot_sticking={"L_Toe": False, "R_Toe": False}, n_iter=10)
        r.robot_data.qpos[:] = pose
        mujoco.mj_forward(r.robot_model, r.robot_data)
        a = mujoco.mj_name2id(r.robot_model, mujoco.mjtObj.mjOBJ_GEOM, "left_leg")
        b = mujoco.mj_name2id(r.robot_model, mujoco.mjtObj.mjOBJ_GEOM, "right_leg")
        distances.append(mujoco.mj_geomDistance(r.robot_model, r.robot_data, a, b, .5, np.zeros(6)))
    assert distances[0] < 0.02
    assert distances[1] >= 0.02 - 1e-6
    assert distances[2] >= 0.0215 - 1e-6  # Per-pair margins above 1 mm reach the actual SOCP.
