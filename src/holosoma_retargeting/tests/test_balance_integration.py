"""Exercise balance targets through the actual SOCP, save and CLI wiring."""

from types import SimpleNamespace

import holosoma_retargeting.src.balance_ipop as ipop_module
import holosoma_retargeting.src.interaction_mesh_retargeter as retargeter_module
import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig, RetargeterConfig
from holosoma_retargeting.examples.robot_retarget import (
    build_retargeter_kwargs_from_config,
    load_retargeted_checkpoint,
)
from holosoma_retargeting.src import balance_socp
from holosoma_retargeting.src.balance import BalanceTarget, foot_side, source_foot_sides
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter, SourceBalanceContext


@pytest.fixture
def force_balance_gate(monkeypatch):
    """Isolate numerical IK/budget tests from the independently tested trigger."""
    monkeypatch.setattr(retargeter_module, "outside_support", lambda *_: 0.02)


@pytest.fixture
def minimal_robot(tmp_path):
    """A free rigid robot with eight sole markers, for a static pipeline smoke test."""
    links = []
    bodies = []
    for side, lateral in (("left", 0.09), ("right", -0.09)):
        for i, (x, y) in enumerate(((-0.06, -0.03), (-0.06, 0.03), (0.06, -0.03), (0.06, 0.03))):
            name = f"{side}_sole_{i}"
            links.append(name)
            bodies.append(f'<body name="{name}" pos="{x} {lateral + y} -0.695"/>')
    xml = '<mujoco><worldbody><geom name="ground" type="plane" size="2 2 0.1"/>'
    xml += '<body name="pelvis"><freejoint/><geom name="torso" type="sphere" size="0.05" mass="1"/>'
    xml += "".join(bodies) + "</body></worldbody></mujoco>"
    model_path = tmp_path / "robot.xml"
    model_path.write_text(xml)
    mapping = {"pelvis": "pelvis", "L_Toe": links[0], "R_Toe": links[4]}
    return SimpleNamespace(
        ROBOT_URDF_FILE=str(model_path.with_suffix(".urdf")),
        OBJECT_NAME="ground",
        ROBOT_DOF=0,
        FOOT_STICKING_LINKS=links,
        DEMO_JOINTS=list(mapping),
        JOINTS_MAPPING=mapping,
        MANUAL_LB={},
        MANUAL_UB={},
        MANUAL_COST={},
        NOMINAL_TRACKING_INDICES=[],
    )


def test_config_is_forwarded_to_single_and_parallel_factory(minimal_robot):
    cfg = RetargeterConfig(balance=BalanceConfig(enable=True))
    kwargs = build_retargeter_kwargs_from_config(cfg, minimal_robot, None, "robot_only")
    assert kwargs["balance"] is cfg.balance


def test_balance_sole_jacobian_matches_rotated_root_fk(minimal_robot):
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True))
    q = np.array([0.0, 0.0, 0.7, 0.8, 0.2, -0.3, 0.4])
    mujoco.mj_normalizeQuat(retargeter.robot_model, q)
    jacobians, _, _ = retargeter._calc_manipulator_jacobians(q, retargeter.foot_links)
    for marker, name in enumerate(retargeter.foot_links):
        numeric = np.zeros((3, len(q)))
        for col in range(len(q)):
            plus, minus = q.copy(), q.copy()
            plus[col] += 1e-6
            minus[col] -= 1e-6
            mujoco.mj_normalizeQuat(retargeter.robot_model, plus)
            mujoco.mj_normalizeQuat(retargeter.robot_model, minus)
            feet_plus = retargeter._balance_kinematics.forward(plus)[1]
            feet_minus = retargeter._balance_kinematics.forward(minus)[1]
            numeric[:, col] = (feet_plus[marker] - feet_minus[marker]) / 2e-6
        np.testing.assert_allclose(jacobians[name], numeric, atol=1e-7)


def test_nearest_feasible_socp_uses_original_ground_limit_and_preserves_pose(minimal_robot):
    from holosoma_retargeting.src.utils import calculate_laplacian_matrix

    r = InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True))
    # A 0.05-m sphere: ground penetration exceeds the original 1-mm allowance
    # by 15 micrometres, matching the scale in the user's frame-188 failure.
    reference = np.array([0, 0, .048985, 1, 0, 0, 0], dtype=float)
    points = r._get_robot_link_positions(reference, list(r.laplacian_match_links.values()))
    ground = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, -.5, 0], [.5, .5, 0]])
    vertices = np.vstack([points, ground])
    desired = vertices.copy()
    desired[:len(points), 0] += .1  # Original Omni tracking would also translate X.
    adjacency = [[j for j in range(len(vertices)) if j != i] for i in range(len(vertices))]
    target = calculate_laplacian_matrix(vertices, adjacency) @ desired
    arguments = dict(q_locked=reference, q_a_n_last=reference.copy(), q_t_last=reference,
                     target_laplacian=target, adj_list=adjacency, obj_pts_local=ground,
                     foot_sticking={"L_Toe": False, "R_Toe": False}, frame_idx=188)
    ordinary, _ = r.solve_single_iteration(**arguments)
    repaired, original_cost = r.solve_single_iteration(
        **arguments, feasibility_reference=reference,
        constraint_margins={"non_penetration": .0085},
    )
    assert ordinary[0] > .01
    assert abs(repaired[0]) < 1e-6
    assert repaired[2] == pytest.approx(.049, abs=1e-6)  # Buffer did not raise this to .0575.
    assert original_cost > .001  # Report Omni cost, not the tiny projection distance.
    assert r._configuration_kinematic_violation(repaired, 188) <= 1e-6


def run_static_clip(retargeter, destination, initial_motion=None, contact_sequences=None):
    count = 6
    q = np.array([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0])
    joints = np.array([[0, 0, 0.7], [-0.06, 0.06, 0.005], [-0.06, -0.12, 0.005]])
    human = np.repeat(joints[None], count, axis=0)
    objects = np.tile([0, 0, 0, 1, 0, 0, 0], (count, 1))
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    contacts = contact_sequences or [{"L_Toe": k > 0, "R_Toe": k > 0} for k in range(count)]
    result, *_ = retargeter.retarget_motion(
        human,
        objects,
        objects,
        ground,
        ground,
        contacts,
        q_a_init=q,
        dest_res_path=str(destination),
        initial_motion=initial_motion,
        initial_cost=0.25,
    )
    return result


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("predictor", ["constant_zmp", "lookahead", "vhip"])
def test_static_motion_full_pipeline_and_saved_diagnostics(tmp_path, minimal_robot, enabled, predictor):
    balance = BalanceConfig(enable=enabled, horizon_frames=5, max_iterations=2, touchdown_predictor=predictor)
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=balance)
    destination = tmp_path / "retargeted.npz"
    result = run_static_clip(retargeter, destination)
    count = len(result)
    assert result.shape == (count, 7)
    with np.load(destination, allow_pickle=False) as saved:
        np.testing.assert_allclose(saved["qpos"], result)
        assert saved["fps"] == balance.fps
        if enabled:
            assert saved["balance_converged"]
            assert saved["balance_planning_mode"] == "frame_xcom_safe_region"
            assert saved["balance_support_margin"] == 0.005
            assert "balance_b_des" not in saved
            assert saved["balance_events"].shape[1] == len(saved["balance_event_columns"])
            assert np.max(saved["balance_final_errors"]) < 1e-5
            assert saved["balance_iterations"] == 0
            assert not saved["balance_triggered_frames"].any()
            assert saved["balance_error_history"].shape == (0, 4)
            assert saved["balance_error_history"].shape[1] == len(saved["balance_error_names"])
            assert saved["balance_foot_targets"].shape == (count, 8, 3)
            np.testing.assert_allclose(saved["balance_phase_shifts"], 0, atol=1e-7)
        else:
            assert "balance_converged" not in saved


@pytest.mark.parametrize("strict", [False, True])
def test_nonconvergence_is_reported_and_iteration_limit_respected(
    tmp_path,
    minimal_robot,
    monkeypatch,
    strict,
    force_balance_gate,
):
    cfg = BalanceConfig(enable=True, horizon_frames=5, max_iterations=2, fail_on_nonconvergence=strict)
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    original_errors = retargeter_module.balance_errors

    def persistent_error(*args, **kwargs):
        errors = original_errors(*args, **kwargs)
        errors["zmp_violation"] = 0.1
        return errors

    monkeypatch.setattr(retargeter_module, "balance_errors", persistent_error)
    destination = tmp_path / "not_converged.npz"
    if strict:
        with pytest.raises(RuntimeError, match="did not converge after 2 iterations"):
            run_static_clip(retargeter, destination)
        assert not destination.exists()
        assert destination.with_name("not_converged_before_balance.npz").exists()
        with np.load(destination.with_name("not_converged_balance_failed.npz"), allow_pickle=False) as failed:
            assert not failed["balance_converged"]
            assert failed["balance_failed_frame"] == 0
            assert failed["balance_frame_iterations"][0] == cfg.max_iterations
            assert failed["balance_checked_zmp_safe_error"].shape == (5, 2)
            assert failed["balance_error_history"].shape[0] == cfg.max_iterations
            assert failed["qpos"].shape == failed["qpos_before_balance"].shape
    else:
        with pytest.warns(RuntimeWarning, match="Frame-wise balance did not converge"):
            run_static_clip(retargeter, destination)
        with np.load(destination, allow_pickle=False) as saved:
            assert not saved["balance_converged"]
            assert saved["balance_iterations"] == 2


@pytest.mark.parametrize("actual_ik", [False, True])
def test_event_ik_uses_only_foot_targets_and_checks_safe_region_and_zmp(
    tmp_path,
    minimal_robot,
    monkeypatch,
    actual_ik,
):
    cfg = BalanceConfig(enable=True, max_iterations=2)
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    original_iterate = retargeter.iterate
    reconstruction_frames = []

    def foot_only(**kwargs):
        target = kwargs.get("balance_target")
        if target is not None:
            assert target.com is None
            reconstruction_frames.append(kwargs["frame_idx"])
        if target is not None and not actual_ik:
            return kwargs["q_n"].copy(), 0.0
        return original_iterate(**kwargs)

    monkeypatch.setattr(retargeter, "iterate", foot_only)
    contacts = [{"L_Toe": True, "R_Toe": frame >= 4} for frame in range(6)]
    # This rigid test robot cannot shift CoM relative to its fixed sole. The
    # chosen algorithm must report failed ZMP, rather than optimize its initial
    # state or invent a CoM target to force acceptance.
    error = "Balance frame 0, iteration 1, IK frame 4" if actual_ik else "Balance frame 0 did not converge"
    with pytest.raises(RuntimeError, match=error):
        run_static_clip(retargeter, tmp_path / "event.npz", contact_sequences=contacts)
    assert reconstruction_frames == (list(range(5)) if actual_ik else list(range(6)) * 2)


def test_reuse_nominal_motion_skips_original_ik_and_saves_checkpoint(tmp_path, minimal_robot, monkeypatch):
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True, horizon_frames=5))
    motion = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    original_iterate = retargeter.iterate

    def reconstruction_only(**kwargs):
        assert kwargs.get("balance_target") is not None
        return original_iterate(**kwargs)

    monkeypatch.setattr(retargeter, "iterate", reconstruction_only)
    destination = tmp_path / "reused.npz"
    result = run_static_clip(retargeter, destination, initial_motion=motion)
    assert result.shape == motion.shape
    with np.load(tmp_path / "reused_before_balance.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["qpos"], motion)
        assert saved["balance_checkpoint"]
        assert saved["cost"] == 0.25


def test_balance_ik_warm_starts_from_reconstructed_stance_not_rotated_nominal(
    tmp_path,
    minimal_robot,
    monkeypatch,
    force_balance_gate,
):
    """A feasible fixed stance must not fail due to a distant SQP linearization."""
    cfg = BalanceConfig(enable=True, horizon_frames=5, ik_target_mode="foot_cost")
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    # The nominal clip rotates both rigid soles after the first contact pose.
    # Balance must restore the fixed anchors, without changing the anchors or
    # removing the trust region to accommodate an inconsistent linearization.
    nominal[1:, 3] = np.cos(0.4 / 2)
    nominal[1:, 6] = np.sin(0.4 / 2)
    original_iterate = retargeter.iterate
    starts = []

    def record_start(**kwargs):
        starts.append(kwargs["q_n"].copy())
        if kwargs["frame_idx"] == 1 and len(starts) == 2:
            # The distant original pose needs the preceding feasible stance.
            np.testing.assert_array_equal(kwargs["q_n"], kwargs["q_t_last"])
        assert kwargs["balance_target"].com is None
        return original_iterate(**kwargs)

    monkeypatch.setattr(retargeter, "iterate", record_start)
    destination = tmp_path / "restored_stance.npz"
    result = run_static_clip(retargeter, destination, initial_motion=nominal)
    assert starts
    np.testing.assert_allclose(result, np.tile(nominal[0], (6, 1)), atol=1e-5)
    with np.load(destination, allow_pickle=False) as saved:
        assert saved["balance_converged"]
        np.testing.assert_array_equal(saved["qpos_before_balance"], nominal)
        np.testing.assert_allclose(saved["balance_phase_shifts"], 0, atol=1e-9)
        np.testing.assert_allclose(saved["balance_foot_targets"], saved["balance_feet"], atol=cfg.contact_tolerance)


def test_later_balance_pass_preserves_same_frame_ik_progress(minimal_robot, monkeypatch, force_balance_gate):
    cfg = BalanceConfig(
        enable=True,
        max_iterations=2,
        horizon_frames=5,
        fail_on_nonconvergence=False,
        ik_target_mode="foot_cost",
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    starts = []
    original_errors = retargeter_module.balance_errors

    def continuing_ik(**kwargs):
        starts.append((kwargs["frame_idx"], kwargs["q_n"].copy()))
        result = kwargs["q_n"].copy()
        result[0] += 1e-4  # Small solver progress still within the anchor tolerance.
        return result, 0.0

    def not_yet_converged(*args, **kwargs):
        errors = original_errors(*args, **kwargs)
        errors["zmp_violation"] = 0.1
        return errors

    monkeypatch.setattr(retargeter, "iterate", continuing_ik)
    monkeypatch.setattr(retargeter_module, "balance_errors", not_yet_converged)
    contacts = [{"L_Toe": True, "R_Toe": True} for _ in nominal]
    contexts = [(None, None, None)] * len(nominal)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        _, metadata = retargeter._refine_balance(nominal.copy(), contexts, contacts, nominal, None, True)
    # Both passes reconstruct all six frames. At frame 1, the second pass
    # continues its own 0.1 mm progress instead of taking frame 0's new solution.
    assert starts[1][0] == starts[7][0] == 1
    assert starts[1][1][0] == 0
    assert starts[7][1][0] == pytest.approx(1e-4)
    assert not metadata["balance_converged"]
    assert metadata["balance_frame_iterations"][0] == cfg.max_iterations


def test_zmp_window_includes_reconstructed_derivative_samples(
    tmp_path,
    minimal_robot,
    monkeypatch,
    force_balance_gate,
):
    """The end of a checked window must not differentiate into stale nominal CoM."""
    cfg = BalanceConfig(enable=True, horizon_frames=3, ik_target_mode="foot_cost")
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    nominal[:, 0] = np.arange(6) * 0.002
    frames = []
    original_iterate = retargeter.iterate

    def record_frame(**kwargs):
        frames.append(kwargs["frame_idx"])
        return original_iterate(**kwargs)

    monkeypatch.setattr(retargeter, "iterate", record_frame)
    result = run_static_clip(retargeter, tmp_path / "derivative_stencil.npz", initial_motion=nominal)
    # Checked horizon is frames 0..2; frames 3 and 4 are required by the
    # 5-sample derivative at frame 2. Reconstructing them changes no threshold.
    assert frames[:5] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(result, np.tile(nominal[0], (6, 1)), atol=1e-5)


@pytest.mark.parametrize("invalid", [None, "frames", "source", "fps", "quaternion"])
def test_load_checkpoint_validates_compatibility(tmp_path, invalid):
    human = np.zeros((6, 3, 3))
    values = {
        "qpos": np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1)),
        "human_joints": human.copy(),
        "fps": 30.0,
        "cost": 0.25,
    }
    if invalid == "frames":
        values["qpos"] = values["qpos"][:5]
    elif invalid == "source":
        values["human_joints"] += 0.1
    elif invalid == "fps":
        values["fps"] = 60.0
    elif invalid == "quaternion":
        values["qpos"][:, 3:7] = 0
    path = tmp_path / "checkpoint.npz"
    np.savez(path, **values)
    if invalid is not None:
        with pytest.raises(ValueError, match="Checkpoint"):
            load_retargeted_checkpoint(path, human, 7, 30.0)
    else:
        motion, cost = load_retargeted_checkpoint(path, human, 7, 30.0)
        np.testing.assert_array_equal(motion, values["qpos"])
        assert cost == 0.25


def test_unsupported_task_fails_before_model_loading(minimal_robot):
    minimal_robot.OBJECT_NAME = "largebox"
    with pytest.raises(ValueError, match="robot_only/ground"):
        InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True))


def test_source_mesh_rebuilds_target_and_never_accumulates_offsets():

    vertices = np.array(
        [
            [0, 0, 0.7],
            [0, 0.1, 0.01],
            [0, -0.1, 0.01],
            [-0.5, -0.5, 0],
            [-0.5, 0.5, 0],
            [0.5, -0.5, 0],
            [0.5, 0.5, 0],
        ],
        dtype=float,
    )
    original = vertices.copy()
    context = SourceBalanceContext(vertices, source_foot_sides(["Pelvis", "L_Toe", "R_Toe"]), vertices[3:])
    zero = np.zeros((2, 2))
    baseline = context.target(zero)
    offsets = np.array([[0.02, -0.01], [0, 0]])
    updated = context.target(offsets)
    assert not np.allclose(updated[0], baseline[0])
    assert context.target(offsets) is updated  # Cached only for identical corrections.
    restored = context.target(zero)
    np.testing.assert_allclose(restored[0], baseline[0])
    np.testing.assert_array_equal(vertices, original)


def test_human_touchdown_reference_uses_source_landmark_and_robot_sole_offset(minimal_robot):

    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True))
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    _, feet = retargeter._balance_kinematics.trajectory(nominal)
    sides = np.array([foot_side(name) for name in retargeter.foot_links])
    labels = source_foot_sides(list(retargeter.laplacian_match_links))
    points = retargeter._get_robot_link_positions(nominal[0], list(retargeter.laplacian_match_links.values()))
    points[1, :2] += [0.04, -0.02]  # Human left toe differs from robot nominal toe.
    context = SourceBalanceContext(points.copy(), labels, np.empty((0, 3)))
    references = retargeter._human_reference_feet(nominal, feet, [context] * 6, sides)
    np.testing.assert_allclose(references[:, sides == 0, :2], feet[:, sides == 0, :2] + [0.04, -0.02])
    np.testing.assert_array_equal(references[:, sides == 1], feet[:, sides == 1])
    np.testing.assert_array_equal(references[:, :, 2], feet[:, :, 2])


def test_source_mode_does_not_add_a_separate_swing_tracking_cost(minimal_robot):

    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True))
    q = np.array([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0])
    _, feet = retargeter._balance_kinematics.forward(q)
    points = retargeter._get_robot_link_positions(q, list(retargeter.laplacian_match_links.values()))
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    context = SourceBalanceContext(
        np.vstack([points, ground]),
        source_foot_sides(list(retargeter.laplacian_match_links)),
        ground,
    )
    lap, adj, pts = context.target(np.zeros((2, 2)))
    results = []
    for offset in (0, 0.1):
        target_feet = feet.copy()
        target_feet[:, 0] += offset
        result, cost = retargeter.iterate(
            q_locked=q,
            q_n=q.copy(),
            q_t_last=q,
            target_laplacian=lap,
            adj_list=adj,
            obj_pts_local=pts,
            foot_sticking={"L_Toe": False, "R_Toe": False},
            balance_target=BalanceTarget(None, target_feet, np.zeros(2, dtype=bool), track_swing=False),
        )
        results.append((result, cost))
    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-10)
    assert results[0][1] == pytest.approx(results[1][1])


def test_future_zmp_violation_does_not_open_correction_loop(tmp_path, minimal_robot, monkeypatch):
    cfg = BalanceConfig(enable=True, fail_on_nonconvergence=False)
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    original_errors = retargeter_module.balance_errors
    checked = []

    def future_zmp_error(*args, **kwargs):
        checked.append((args[5], args[6]))
        errors = original_errors(*args, **kwargs)
        errors["zmp_violation"] = 0.1
        return errors

    def unexpected_ik(**kwargs):
        pytest.fail("No current XCoM trigger: correction IK must not execute")

    monkeypatch.setattr(retargeter_module, "balance_errors", future_zmp_error)
    monkeypatch.setattr(retargeter, "iterate", unexpected_ik)
    destination = tmp_path / "monitor_only.npz"
    with pytest.warns(RuntimeWarning, match="did not converge"):
        result = run_static_clip(retargeter, destination, initial_motion=nominal)
    np.testing.assert_array_equal(result, nominal)
    assert checked == [(0, 5)]  # Only final verification, no per-frame correction checks.
    with np.load(destination, allow_pickle=False) as saved:
        assert not saved["balance_converged"]  # Gate never waives ZMP acceptance.
        assert not saved["balance_triggered_frames"].any()
        assert saved["balance_total_iterations"] == 0
        assert saved["balance_error_history"].shape == (0, 4)


def test_only_current_xcom_starts_loop_and_skips_earlier_frames(minimal_robot, monkeypatch):
    cfg = BalanceConfig(enable=True, ik_target_mode="foot_cost")
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (6, 1))
    actual_states = retargeter_module.motion_states

    def states_with_future_excursion(com, dt, height, **kwargs):
        velocity, xi, zmp = actual_states(com, dt, height, **kwargs)
        xi[2, 0] = 0.08
        velocity[2, 0] = 0.08 * np.sqrt(9.81 / com[2, 2])
        return velocity, xi, zmp

    def unexpected_ik(**kwargs):
        pytest.fail("There is no scheduled future step; IK must not run")

    monkeypatch.setattr(retargeter_module, "motion_states", states_with_future_excursion)
    monkeypatch.setattr(retargeter, "iterate", unexpected_ik)
    contacts = [{"L_Toe": True, "R_Toe": True} for _ in nominal]
    with pytest.raises(RuntimeError, match="Frame 2: XCoM outside support, but no future touchdown"):
        retargeter._refine_balance(nominal.copy(), [None] * 6, contacts, nominal, None, True)


def test_ipop_static_full_pipeline_is_separate_and_leaves_omni_weights_unchanged(tmp_path, minimal_robot):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="ipop",
        touchdown_ik_timing="continuous",
        touchdown_predictor="vhip",
        max_iterations=2,
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    original_weight = retargeter.laplacian_weights
    destination = tmp_path / "ipop_static.npz"
    result = run_static_clip(retargeter, destination)
    assert retargeter.laplacian_weights == original_weight
    with np.load(destination, allow_pickle=False) as saved:
        assert saved["balance_planning_mode"] == "ipop_future_foot"
        assert saved["balance_converged"]
        assert saved["balance_total_iterations"] == 0
        np.testing.assert_allclose(saved["balance_foot_weights"], cfg.foot_position_weight)
        np.testing.assert_allclose(saved["qpos"], result)


def test_ipop_budget_exhaustion_continues_to_following_frames(tmp_path, minimal_robot):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="ipop",
        touchdown_ik_timing="continuous",
        touchdown_predictor="vhip",
        max_iterations=1,
        ipop_population=2,
        ik_iterations=2,
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    destination = tmp_path / "ipop_continue.npz"
    contacts = [{"L_Toe": True, "R_Toe": frame >= 4} for frame in range(6)]
    run_static_clip(retargeter, destination, contact_sequences=contacts)
    with np.load(destination, allow_pickle=False) as saved:
        assert not saved["balance_converged"]
        np.testing.assert_array_equal(saved["balance_frame_iterations"][:4], 1)
        assert saved["balance_feasible_frames"][:4].all()
        assert saved["balance_failed_frames"].size >= 4
        assert len(np.unique(saved["balance_ipop_history"][:, 0])) == 4


def test_ipop_progress_pauses_frame_and_delegates_collision_to_omni(tmp_path, minimal_robot, monkeypatch):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="ipop",
        touchdown_ik_timing="continuous",
        touchdown_predictor="vhip",
        max_iterations=1,
        ipop_population=2,
        ik_iterations=2,
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    events = []

    class Progress:
        def __init__(self, **kwargs):
            self.n = 0
            self.total = kwargs["total"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append(("closed", self.n, self.total))

        def set_postfix_str(self, text):
            events.append(("status", self.n, text))

        def update(self, amount):
            self.n += amount
            events.append(("advance", self.n, ""))

        def write(self, text):
            events.append(("message", self.n, text))

    def no_duplicate_global_check(*args, **kwargs):
        pytest.fail("IPOP must delegate collision/joint constraints to Omni IK")

    monkeypatch.setattr(ipop_module, "tqdm", Progress)
    monkeypatch.setattr(retargeter, "_balance_kinematic_violation", no_duplicate_global_check)
    contacts = [{"L_Toe": True, "R_Toe": frame >= 4} for frame in range(6)]
    run_static_clip(retargeter, tmp_path / "progress.npz", contact_sequences=contacts)
    paused = [event for event in events if event[0] == "status" and "PAUSED frame=0" in event[2]]
    assert paused
    assert all(event[1] == 0 for event in paused)
    assert any("IK frame=0" in event[2] for event in paused)
    assert events[-1] == ("closed", 6, 6)
    assert retargeter.activate_joint_limits
    assert retargeter.activate_obj_non_penetration


def test_ipop_candidate_only_solves_current_frame(tmp_path, minimal_robot, monkeypatch):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="ipop",
        touchdown_ik_timing="continuous",
        touchdown_predictor="vhip",
        max_iterations=1,
        ipop_population=2,
        ik_iterations=2,
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    original_iterate = retargeter.iterate
    visited = []

    def one_candidate(evaluate, initial, search_cfg, seed, **kwargs):
        frame = kwargs["frame"]
        baseline = evaluate.__kwdefaults__["motion"].copy()
        candidate = evaluate(initial)
        assert candidate is not None
        others = np.arange(len(baseline)) != frame
        np.testing.assert_array_equal(candidate.payload["motion"][others], baseline[others])
        visited.append(frame)
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    def record_ik(**kwargs):
        if kwargs.get("balance_target") is not None:
            # The search callback completes one baseline evaluation per frame.
            expected = len(visited)
            assert kwargs["frame_idx"] == expected
        return original_iterate(**kwargs)

    monkeypatch.setattr(ipop_module, "search_ipop", one_candidate)
    monkeypatch.setattr(retargeter, "iterate", record_ik)
    contacts = [{"L_Toe": True, "R_Toe": frame >= 4} for frame in range(6)]
    run_static_clip(retargeter, tmp_path / "current_only.npz", contact_sequences=contacts)
    assert visited == [0, 1, 2, 3]


def test_ipop_at_frame_nine_never_solves_or_overwrites_other_frames(minimal_robot, monkeypatch):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="ipop",
        touchdown_ik_timing="continuous",
        touchdown_predictor="vhip",
        max_iterations=1,
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    nominal = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (12, 1))
    points = retargeter._get_robot_link_positions(nominal[0], list(retargeter.laplacian_match_links.values()))
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    labels = source_foot_sides(list(retargeter.laplacian_match_links))
    contexts = [SourceBalanceContext(np.vstack([points, ground]), labels, ground) for _ in nominal]
    contacts = [{"L_Toe": True, "R_Toe": frame != 9} for frame in range(12)]
    calls = []

    def current_ik(**kwargs):
        calls.append(kwargs["frame_idx"])
        result = kwargs["q_n"].copy()
        result[0] += 1e-5
        return result, 0.0

    def one_candidate(evaluate, initial, search_cfg, seed, **kwargs):
        assert kwargs["frame"] == 9
        candidate = evaluate(initial)
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    monkeypatch.setattr(retargeter, "iterate", current_ik)
    monkeypatch.setattr(ipop_module, "search_ipop", one_candidate)
    result, _ = retargeter._refine_balance(nominal.copy(), contexts, contacts, nominal, None, True)
    assert calls == [9]
    other_frames = np.arange(12) != 9
    np.testing.assert_array_equal(result[other_frames], nominal[other_frames])
    assert result[9, 0] != nominal[9, 0]


def test_socp_full_pipeline_does_not_call_cma_or_solve_other_frames(tmp_path, minimal_robot, monkeypatch):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="socp",
        touchdown_ik_timing="continuous",
        touchdown_predictor="vhip",
        max_iterations=1,
        ik_iterations=2,
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    original_search = balance_socp.search_socp
    checked = []

    def no_cma(*args, **kwargs):
        pytest.fail("SOCP mode must never invoke CMA-ES")

    def guarded_search(evaluate, initial, search_cfg, **kwargs):
        frame = kwargs["frame"]
        baseline = evaluate.__kwdefaults__["motion"].copy()

        def current_only(shift):
            result = evaluate(shift)
            if result is not None:
                others = np.arange(len(baseline)) != frame
                np.testing.assert_array_equal(result.payload["motion"][others], baseline[others])
                checked.append(frame)
            return result

        return original_search(current_only, initial, search_cfg, **kwargs)

    monkeypatch.setattr(ipop_module, "search_ipop", no_cma)
    monkeypatch.setattr(balance_socp, "search_socp", guarded_search)
    contacts = [{"L_Toe": True, "R_Toe": frame >= 4} for frame in range(6)]
    destination = tmp_path / "socp.npz"
    run_static_clip(retargeter, destination, contact_sequences=contacts)
    assert checked
    with np.load(destination, allow_pickle=False) as saved:
        assert saved["balance_optimizer"] == "socp"
        assert saved["balance_ik_scope"] == "current_frame_only"
        assert saved["balance_iterations"] <= cfg.max_iterations


def test_accepted_plan_xy_is_enforced_by_actual_omni_ik(minimal_robot):
    cfg = BalanceConfig(enable=True)
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    q = np.array([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0])
    points = retargeter._get_robot_link_positions(q, list(retargeter.laplacian_match_links.values()))
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    context = SourceBalanceContext(
        np.vstack([points, ground]), source_foot_sides(list(retargeter.laplacian_match_links)), ground
    )
    lap, adj, obj = context.target(np.zeros((2, 2)))
    desired = retargeter._balance_kinematics.forward(q)[1]
    desired[:, 0] += 0.015
    pose, _ = retargeter.iterate(
        q_locked=q,
        q_n=q.copy(),
        q_t_last=q.copy(),
        target_laplacian=lap,
        adj_list=adj,
        obj_pts_local=obj,
        foot_sticking={"L_Toe": False, "R_Toe": False},
        n_iter=10,
        frame_idx=1,
        balance_target=BalanceTarget(
            None, desired, np.array([False, False]), track_swing=False, track_xy_sides=np.array([True, True])
        ),
    )
    actual = retargeter._balance_kinematics.forward(pose)[1]
    assert np.abs(actual[:, :2] - desired[:, :2]).max() <= cfg.contact_tolerance * 1.1


@pytest.mark.parametrize("source_turn", [10.0, 20.0])
def test_balance_stance_matches_original_omni_xy_window(minimal_robot, source_turn):
    cfg = BalanceConfig(enable=True)
    r = InteractionMeshRetargeter(minimal_robot, None, balance=cfg, foot_sticking_tolerance=0.02)
    q = np.array([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0])
    previous = r._balance_kinematics.forward(q)[1]
    points = r._get_robot_link_positions(q, list(r.laplacian_match_links.values()))
    theta = np.deg2rad(source_turn)
    centre = previous[:4, :2].mean(axis=0)
    points[:, :2] = (points[:, :2] - centre) @ np.array(
        [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
    ) + centre
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    context = SourceBalanceContext(
        np.vstack([points, ground]), source_foot_sides(list(r.laplacian_match_links)), ground
    )
    lap, adj, obj = context.target(np.zeros((2, 2)))
    results = []
    for target in (
        None,
        BalanceTarget(None, previous, np.array([True, False]), track_swing=False, relative_stance=True),
    ):
        pose, _ = r.iterate(
            q_locked=q,
            q_n=q.copy(),
            q_t_last=q.copy(),
            target_laplacian=lap,
            adj_list=adj,
            obj_pts_local=obj,
            foot_sticking={"L_Toe": True, "R_Toe": False},
            n_iter=10,
            frame_idx=1,
            balance_target=target,
        )
        results.append(pose)
    np.testing.assert_allclose(results[1], results[0], atol=1e-7)
    actual = r._balance_kinematics.forward(results[1])[1]
    assert np.abs(actual[:4, :2] - previous[:4, :2]).max() <= r.foot_sticking_tolerance * 1.1
    a = previous[:4, :2] - previous[:4, :2].mean(axis=0)
    b = actual[:4, :2] - actual[:4, :2].mean(axis=0)
    yaw = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
    assert abs(np.rad2deg(yaw)) > 2  # No invented 2-degree angular limit.


def test_planted_center_does_not_drift_back_to_omni_but_can_turn(minimal_robot):
    r = InteractionMeshRetargeter(minimal_robot, None, balance=BalanceConfig(enable=True), foot_sticking_tolerance=0.02)
    q = np.array([0.04, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0])
    anchor = r._balance_kinematics.forward(q)[1]
    points = r._get_robot_link_positions(q, list(r.laplacian_match_links.values()))
    theta = np.deg2rad(20.0)
    centre = anchor[:4, :2].mean(axis=0)
    points[:, :2] = (points[:, :2] - centre) @ np.array(
        [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
    ) + centre
    points[:, 0] -= 0.04  # Strong competing source still wants the old placement.
    ground = np.array([[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]])
    context = SourceBalanceContext(
        np.vstack([points, ground]), source_foot_sides(list(r.laplacian_match_links)), ground
    )
    lap, adj, obj = context.target(np.zeros((2, 2)))
    for frame in range(1, 9):
        q, _ = r.iterate(
            q_locked=q,
            q_n=q.copy(),
            q_t_last=q.copy(),
            target_laplacian=lap,
            adj_list=adj,
            obj_pts_local=obj,
            foot_sticking={"L_Toe": True, "R_Toe": False},
            n_iter=10,
            frame_idx=frame,
            balance_target=BalanceTarget(
                None, anchor, np.array([True, False]), track_swing=False, relative_stance=True, fixed_stance_center=True
            ),
        )
        actual = r._balance_kinematics.forward(q)[1]
        np.testing.assert_allclose(
            actual[:4].mean(axis=0), anchor[:4].mean(axis=0), atol=r.balance.contact_tolerance * 1.1
        )
        np.testing.assert_allclose(actual[:4, 2], anchor[:4, 2], atol=r.balance.contact_tolerance * 1.1)
    a = anchor[:4, :2] - anchor[:4, :2].mean(axis=0)
    b = actual[:4, :2] - actual[:4, :2].mean(axis=0)
    yaw = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
    assert abs(np.rad2deg(yaw)) > 2


@pytest.mark.parametrize("reuse_preview", [False, True])
@pytest.mark.parametrize("timing", ["continuous", "pre_touchdown", "leg_chain_10"])
def test_socp_pipeline_runs_ordinary_omni_per_frame_even_with_saved_preview(
    tmp_path, minimal_robot, monkeypatch, reuse_preview, timing
):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="socp",
        touchdown_ik_timing=timing,
        touchdown_predictor="vhip",
        ik_target_mode="source_mesh",
        xcom_trigger_threshold=1.0,
    )
    r = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    original_iterate = r.iterate
    original_refine = r._refine_balance
    events = []

    def record_omni(**kwargs):
        if timing == "leg_chain_10" or kwargs.get("balance_target") is None:
            events.append((kwargs["frame_idx"], "omni"))
        return original_iterate(**kwargs)

    def refine(*args, **kwargs):
        # Preparation has not solved Omni or published any pose.
        assert not events
        callback = kwargs["on_commit"]

        def commit(frame, pose):
            events.append((frame, "commit"))
            callback(frame, pose)

        kwargs["on_commit"] = commit
        return original_refine(*args, **kwargs)

    monkeypatch.setattr(r, "iterate", record_omni)
    monkeypatch.setattr(r, "_refine_balance", refine)
    preview = np.tile([0, 0, 0.7, 1, 0, 0, 0], (6, 1)) if reuse_preview else None
    destination = tmp_path / "frame_flow.npz"
    run_static_clip(r, destination, initial_motion=preview)
    assert events == [(t, stage) for t in range(6) for stage in ("omni", "commit")]
    with np.load(destination) as saved:
        assert saved["balance_frame_flow"] == (
            "source_plan_add_offsets_single_omni_commit"
            if timing == "leg_chain_10"
            else "source_omni_trial_gate_socp_foot_ik_commit"
        )
        assert saved["balance_nominal_costs"].shape == (6,)
        assert saved["balance_preview_source"] == ("saved_motion" if reuse_preview else "human_motion_robot_mass_proxy")
        assert saved["balance_converged"]


@pytest.mark.parametrize(
    ("preview_source", "with_cache", "message"),
    [
        ("human", True, "Human-only preview"),
        ("saved", False, "Saved preview requires"),
    ],
)
def test_preview_source_guard(tmp_path, minimal_robot, preview_source, with_cache, message):
    cfg = BalanceConfig(
        enable=True, placement_optimizer="socp", touchdown_predictor="vhip", preview_source=preview_source
    )
    retargeter = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    saved = np.tile([0, 0, 0.7, 1, 0, 0, 0], (6, 1)) if with_cache else None
    with pytest.raises(ValueError, match=message):
        run_static_clip(retargeter, tmp_path / "invalid_preview.npz", initial_motion=saved)


@pytest.mark.parametrize("supported", [[True, True, False, False, True, True], [False] * 6])
def test_public_source_flow_uses_original_omni_in_flight_and_resumes_contact(
    tmp_path, minimal_robot, monkeypatch, supported
):
    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="socp",
        touchdown_predictor="vhip",
        touchdown_ik_timing="leg_chain_10",
        ik_target_mode="source_mesh",
        xcom_trigger_threshold=1.0,
    )
    r = InteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    calls = []
    original_iterate = r.iterate

    def record(**kwargs):
        calls.append((kwargs["frame_idx"], kwargs["balance_target"], kwargs["foot_sticking"]))
        return original_iterate(**kwargs)

    monkeypatch.setattr(r, "iterate", record)
    contacts = [{"L_Toe": value, "R_Toe": value} for value in supported]
    destination = tmp_path / "flight.npz"
    result = run_static_clip(r, destination, contact_sequences=contacts)
    assert [frame for frame, _, _ in calls] == list(range(6))
    flight = ~np.array(supported)
    for frame in np.flatnonzero(flight):
        assert calls[frame][1] is None
        assert not any(calls[frame][2].values())
    if any(supported):
        # New touchdown is latched at frame 4; normal balance anchors resume at 5.
        assert calls[4][1] is None
        assert calls[5][1].fixed_stance_center
    with np.load(destination, allow_pickle=False) as saved:
        assert len(saved["qpos"]) == len(result) == 6
        np.testing.assert_array_equal(saved["balance_flight_frames"], flight)
        np.testing.assert_array_equal(saved["balance_contacts"].any(axis=1), supported)
        assert np.isnan(saved["balance_xcom"][flight]).all()
        assert np.isnan(saved["balance_zmp"][flight]).all()
        np.testing.assert_array_equal(saved["balance_diagnostic_valid_frames"], supported)
        assert not saved["balance_triggered_frames"][flight].any()
        assert not saved["balance_search_window_frames"][flight].any()
        assert (saved["balance_motion_fallback"][flight] == "flight_omni").all()
        assert saved["balance_flight_policy"] == "original_omni_no_balance"


@pytest.mark.parametrize("flight", [False, True])
@pytest.mark.parametrize("gate_active", [False, True])
def test_joint_socp_runner_keeps_current_frame_scope_and_has_shared_variables(
    tmp_path, minimal_robot, monkeypatch, flight, gate_active
):
    from holosoma_retargeting.src import balance_coupled_socp as joint  # noqa: PLC0415

    cfg = BalanceConfig(
        enable=True,
        placement_optimizer="socp",
        touchdown_predictor="vhip",
        touchdown_ik_timing="leg_chain_10",
        preview_source="human",
    )
    r = joint.CoupledInteractionMeshRetargeter(minimal_robot, None, balance=cfg)
    frames = []
    joint_steps = []
    original = r.solve_single_iteration

    def record(**kw):
        frames.append(kw["frame_idx"])
        result = original(**kw)
        if kw.get("coupled_step") is not None:
            step = kw["coupled_step"]
            joint_steps.append((kw["frame_idx"], step.solution.copy(), step.residual_q.copy()))
        return result

    monkeypatch.setattr(r, "solve_single_iteration", record)
    monkeypatch.setattr(joint, "outside_support", lambda *_: 0.12 if gate_active else 0.0)
    original_search = joint.solve_frame
    search_calls = []

    def guarded_search(*args, **kwargs):
        assert gate_active, "Balanced frame entered foot search"
        assert args[10] is not None
        search_calls.append(args[5])
        return original_search(*args, **kwargs)

    monkeypatch.setattr(joint, "solve_frame", guarded_search)
    if not gate_active:

        def forbidden_prediction(*_args, **_kwargs):
            raise AssertionError("Balanced frame ran VHIP foot search")

        monkeypatch.setattr(joint, "state_forecast", forbidden_prediction)
    monkeypatch.setattr(
        balance_socp,
        "search_socp",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Old foot-only solver called")),
    )
    contacts = [{"L_Toe": i > 0, "R_Toe": i == 5} for i in range(6)]
    if flight:
        contacts[2] = {"L_Toe": False, "R_Toe": False}
    destination = tmp_path / "joint.npz"
    result = run_static_clip(r, destination, contact_sequences=contacts)
    assert result.shape == (6, 7) and frames == sorted(frames)
    assert max(frames) == 5
    if not gate_active:
        assert not joint_steps and not search_calls
    elif not flight:
        assert joint_steps and search_calls
        assert any(np.linalg.norm(jac) > 0 for _, _, jac in joint_steps)
    else:
        assert all(frame != 2 for frame, _, _ in joint_steps)
    with np.load(destination, allow_pickle=False) as saved:
        assert saved["balance_frame_flow"] == "joint_current_ik_foot_socp"
        assert saved["balance_ik_scope"] == "current_frame_only"
        assert saved["balance_frame_iterations"].max() <= 10
        if not gate_active:
            assert not saved["balance_joint_search_frames"].any()
            assert not saved["balance_frame_iterations"].any()
            assert not saved["balance_phase_shifts"].any()
        assert "balance_xcom_hull_weight" not in saved
        assert np.isfinite(saved["balance_joint_solver_costs"]).all()
        assert not saved["balance_plan_execution_failed"].any()
