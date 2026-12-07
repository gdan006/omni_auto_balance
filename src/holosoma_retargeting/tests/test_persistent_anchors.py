"""Phase anchors survive inactive paths, fallbacks and changes to the opposite foot."""

from functools import partial
from types import SimpleNamespace

import holosoma_retargeting.src.balance_persistent_anchors as pa
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance import BalanceRefinementError, BalanceTarget
from holosoma_retargeting.src.balance_com_hull import CoMHullConfig
from holosoma_retargeting.src.balance_com_hull_double_support import DoubleSupportConfig
from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterConfig
from holosoma_retargeting.src.balance_smooth_leg_trajectory import SmoothLegConfig
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


def fake_pass(monkeypatch, *, drift=True, failed_frame=None, safe_fallback=False):
    count = 8
    rect = np.array([[-.04, -.03, 0], [-.04, .03, 0], [.04, -.03, 0], [.04, .03, 0]])
    feet = np.tile(np.vstack([rect, rect + [.4, 0, 0]]), (count, 1, 1))
    if drift:
        feet[:, :4, 0] += np.arange(count)[:, None] * .01
    feet[:, 4:, 0] += np.arange(count)[:, None] * .02
    baseline = feet.reshape(count, -1).copy()
    planned = baseline.copy()
    planned[4:, :12:3] += .11  # The old inactive-path branch would adopt this pose.
    contacts = np.array([[True, True]] * 4 + [[True, False]] * 2 + [[False, False], [True, False]])
    active = np.zeros((count, 2), dtype=bool)
    active[1:4, 1] = True
    if safe_fallback:
        contacts[:] = [True, False]
        active[1:, 1] = True
    sides = np.array([0] * 4 + [1] * 4)
    paths = np.stack([feet[:, sides == s, :2].mean(axis=1) for s in (0, 1)], axis=1)
    monkeypatch.setattr(pa, "plan_leg_paths", lambda *a: (paths.copy(), active.copy(), []))
    monkeypatch.setattr(pa, "identify_leg", lambda *a: SimpleNamespace(qpos_indices=np.array([], dtype=int)))
    calls = []

    def iterate(**kwargs):
        calls.append(kwargs)
        if kwargs["frame_idx"] == failed_frame:
            raise RuntimeError("IK infeasible")
        return kwargs["balance_target"].feet.reshape(-1).copy(), 0

    r = SimpleNamespace(
        smooth_leg=SmoothLegConfig(), balance=BalanceConfig(enable=True),
        forward_center=ForwardCenterConfig(), com_hull=CoMHullConfig(), double_support=DoubleSupportConfig(),
        _balance_kinematics=SimpleNamespace(
            foot_ids=np.arange(8),
            forward=lambda q: (np.array([.2, 0, .7]), q.reshape(8, 3).copy()),
            trajectory=lambda q: (np.tile([.2, 0, .7], (len(q), 1)), q.reshape(-1, 8, 3).copy()),
        ),
        robot_model=object(), q_a_indices=np.arange(24), foot_sticking_tolerance=.001,
        foot_links=[f"{side}_{i}" for side in ("left", "right") for i in range(4)],
        laplacian_match_links=dict.fromkeys(["L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe"]),
        w_nominal_tracking_init=0, nominal_tracking_tau=1, iterate=iterate,
    )
    contexts = [SimpleNamespace(target_point_offsets=lambda offsets: (np.zeros((8, 3)), [], np.empty((0, 3))))] * count
    metadata = dict(qpos_before_balance=baseline.copy())
    sequences = [{"L_Toe": bool(a), "R_Toe": bool(b)} for a, b in contacts]
    args = (r, planned, metadata, contexts, sequences, baseline, None, True)
    return args, contacts, calls


def test_anchor_is_not_reset_when_other_leg_path_ends(monkeypatch):
    args, contacts, calls = fake_pass(monkeypatch)
    output, meta = pa.PersistentAnchorRetargeter._smooth_leg_pass(*args)
    feet = output.reshape(-1, 8, 3)
    centres = feet[:, :4].mean(axis=1)
    np.testing.assert_allclose(centres[:6], np.tile(centres[0], (6, 1)), atol=1e-12)
    assert any(c["frame_idx"] == 4 for c in calls)  # active=False, but the stance anchor still needs IK.
    assert meta["balance_anchor_phase_starts"][:6, 0].tolist() == [0] * 6
    assert meta["balance_anchor_phase_starts"][7, 0] == 7
    assert centres[7, 0] != centres[0, 0]  # A new anchor is legal after liftoff.
    assert not np.array_equal(output[4], output[5])  # Swing motion continues; no previous-pose copying.
    assert meta["balance_anchor_ok"]
    assert all(call["candidate_violation"] is not None for call in calls)


def test_unsafe_same_frame_fallback_is_rejected_without_rebasing_anchor(monkeypatch):
    args, _, _ = fake_pass(monkeypatch, failed_frame=4)
    with pytest.raises(BalanceRefinementError, match="phase anchors unchanged") as error:
        pa.PersistentAnchorRetargeter._smooth_leg_pass(*args)
    saved = error.value.diagnostics
    assert saved["failure_frame"] == saved["accepted_frames"] == len(saved["qpos"]) == 4
    assert saved["failed_foot_target"].shape == (8, 3)
    assert saved["failed_hard_sides"].tolist() == [True, False]
    centres = saved["balance_feet_after"][:, :4].mean(axis=1)
    np.testing.assert_allclose(centres, np.tile(centres[0], (4, 1)), atol=1e-12)


def test_safe_same_frame_omni_fallback_preserves_phase_anchor(monkeypatch):
    args, _, _ = fake_pass(monkeypatch, drift=False, failed_frame=3, safe_fallback=True)
    output, meta = pa.PersistentAnchorRetargeter._smooth_leg_pass(*args)
    assert meta["balance_anchor_frame_modes"][3] == "fallback_nominal_anchor_valid"
    assert meta["balance_anchor_phase_starts"][:, 0].tolist() == [0] * 8
    assert meta["balance_anchor_ok"] and not meta["balance_converged"]
    assert not np.array_equal(output[3], output[2])  # Uses current-frame Omni, not a frozen earlier frame.


def test_no_planned_paths_still_holds_original_anchor(monkeypatch):
    args, _, calls = fake_pass(monkeypatch)
    old = pa.plan_leg_paths

    def no_paths(*a):
        paths, active, records = old(*a)
        return paths, np.zeros_like(active), records

    monkeypatch.setattr(pa, "plan_leg_paths", no_paths)
    output, meta = pa.PersistentAnchorRetargeter._smooth_leg_pass(*args)
    centres = output.reshape(-1, 8, 3)[:, :4].mean(axis=1)
    np.testing.assert_allclose(centres[:6], np.tile(centres[0], (6, 1)), atol=1e-12)
    assert calls and meta["balance_anchor_ok"]


def test_rotation_at_fixed_centre_is_allowed_with_original_yaw_window():
    rect = np.array([[-.04, -.03, 0], [-.04, .03, 0], [.04, -.03, 0], [.04, .03, 0]])
    feet = np.vstack([rect, rect + [.4, 0, 0]])
    sides = np.array([0] * 4 + [1] * 4)
    target = BalanceTarget(None, feet, np.array([True, False]), relative_stance=True, fixed_stance_center=True)
    rotated = feet.copy()
    angle = .01
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated[:4, :2] = rect[:, :2] @ rotation.T
    assert pa.anchored_pose_valid(rotated, feet, sides, target, .001, .001)
    translated = rotated.copy()
    translated[:4, 0] += .003
    assert not pa.anchored_pose_valid(translated, feet, sides, target, .001, .001)


def test_invalid_anchor_tolerance_rejected():
    with pytest.raises(ValueError):
        pa.PersistentAnchorConfig(tolerance=0)


@pytest.mark.parametrize("frame", [0, 147, 188, 1473])
@pytest.mark.parametrize("all_invalid", [False, True])
def test_best_iterate_checks_marker_window_before_cost_ranking(frame, all_invalid):
    # The first two marker errors are those reproduced at the user's frame 147.
    errors = [.0012427053551222755, .0009999441642669638, .0013]
    if all_invalid:
        errors = [.0012427053551222755] * 3
    poses = [np.array([np.arcsin(error / .1), index, 0.0]) for index, error in enumerate(errors)]
    costs = [1., 2., .5]
    rect = np.array([[-.1, 0., 0.], [.1, 0., 0.]])
    previous_feet = np.vstack([rect + [0, .1, 0], rect + [0, -.1, 0]])
    sides = np.array([0, 0, 1, 1])
    target = BalanceTarget(None, previous_feet, np.array([True, False]),
                           relative_stance=True, fixed_stance_center=True)

    def forward(q):
        points = previous_feet.copy()
        rot = np.array([[np.cos(q[0]), -np.sin(q[0])], [np.sin(q[0]), np.cos(q[0])]])
        points[:2, :2] = rect[:, :2] @ rot.T + [0, .1]
        return np.array([0, 0, .7]), points

    calls = []
    r = SimpleNamespace(q_a_indices=np.arange(3), foot_links=["left_0", "left_1", "right_0", "right_1"],
                        balance=BalanceConfig(), _balance_kinematics=SimpleNamespace(forward=forward))

    def solve(**kwargs):
        index = len(calls)
        calls.append(kwargs)
        return poses[index].copy(), costs[index]

    r.solve_single_iteration = solve

    def validate(pose):
        _, feet = forward(pose)
        return pa.anchored_pose_violation(feet, previous_feet, sides, target, .001, .001)

    kwargs = dict(q_locked=np.zeros(3), q_n=np.zeros(3), q_t_last=np.zeros(3),
                  target_laplacian=np.empty((0, 3)), adj_list=[], obj_pts_local=np.empty((0, 3)),
                  foot_sticking={}, frame_idx=frame, n_iter=3, balance_target=target,
                  retain_best_feasible=True, candidate_violation=validate)
    if all_invalid:
        with pytest.raises(RuntimeError, match="best additional FK violation"):
            InteractionMeshRetargeter.iterate(r, **kwargs)
    else:
        pose, cost = InteractionMeshRetargeter.iterate(r, **kwargs)
        np.testing.assert_array_equal(pose, poses[1])
        assert cost == 2. and validate(pose) == 0.
    assert len(calls) == 3 and all(call["frame_idx"] == frame for call in calls)


def test_real_socp_holds_phase_anchor_after_nominal_foot_moves(tmp_path, monkeypatch):
    from holosoma_retargeting.src.balance import source_foot_sides
    from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext

    bodies, links = [], []
    for side, y in [("left", .09), ("right", -.09)]:
        markers = []
        for i, (x, dy) in enumerate([(-.06, -.03), (-.06, .03), (.06, -.03), (.06, .03)]):
            name = f"{side}_sole_{i}"
            links.append(name)
            markers.append(f'<body name="{name}" pos="{x} {dy} -.695"/>')
        bodies.append(
            f'<body name="{side}_leg" pos="0 {y} 0"><joint name="{side}_hinge" type="hinge" axis="0 1 0" range="-1 1"/>'
            '<geom type="sphere" size=".03" mass=".1" pos="0 0 -.3"/>' + "".join(markers) + "</body>"
        )
    xml = tmp_path / "robot.xml"
    xml.write_text(
        '<mujoco><compiler angle="radian"/><worldbody><geom name="ground" type="plane" size="2 2 .1"/>'
        '<body name="pelvis"><freejoint/><geom type="sphere" size=".05" mass="1"/>'
        + "".join(bodies) + "</body></worldbody></mujoco>"
    )
    mapping = {"pelvis": "pelvis", "L_Toe": links[0], "R_Toe": links[4]}
    constants = SimpleNamespace(
        ROBOT_URDF_FILE=str(xml.with_suffix(".urdf")), OBJECT_NAME="ground", ROBOT_DOF=2,
        FOOT_STICKING_LINKS=links, DEMO_JOINTS=list(mapping), JOINTS_MAPPING=mapping,
        MANUAL_LB={}, MANUAL_UB={}, MANUAL_COST={}, NOMINAL_TRACKING_INDICES=[],
    )
    r = pa.PersistentAnchorRetargeter(constants, None, balance=BalanceConfig(enable=True))
    q = np.array([0, 0, .7, 1, 0, 0, 0, 0, 0], dtype=float)
    baseline = np.tile(q, (6, 1))
    baseline[:, 0] += np.arange(6) * .002
    ground = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, -.5, 0], [.5, .5, 0]])
    contexts = [
        SourceBalanceContext(
            np.vstack([r._get_robot_link_positions(pose, list(mapping.values())), ground]),
            source_foot_sides(list(mapping)), ground,
        ) for pose in baseline
    ]
    _, nominal_feet = r._balance_kinematics.trajectory(baseline)
    paths = np.stack([nominal_feet[:, :4, :2].mean(axis=1), nominal_feet[:, 4:, :2].mean(axis=1)], axis=1)
    monkeypatch.setattr(pa, "plan_leg_paths", lambda *a: (paths, np.zeros((6, 2), dtype=bool), []))
    output, metadata = r._smooth_leg_pass(
        baseline, dict(qpos_before_balance=baseline.copy()), contexts,
        [{"L_Toe": True, "R_Toe": False}] * 6, baseline, None, True,
    )
    # Independent nonlinear FK of the returned poses, not just logged targets.
    _, actual = r._balance_kinematics.trajectory(output)
    centres = actual[:, :4].mean(axis=1)
    assert np.max(np.abs(centres - centres[0])) <= .0011
    assert np.max(np.abs(nominal_feet[:, :4].mean(axis=1) - centres[0])) > .009
    assert metadata["balance_anchor_phase_starts"][:, 0].tolist() == [0] * 6
    assert (metadata["balance_anchor_frame_modes"][1:] == "persistent_anchor_ik").all()
    assert metadata["balance_anchor_ok"]


def test_new_runner_keeps_original_omni_stage_separate(tmp_path, monkeypatch):
    from holosoma_retargeting.examples import robot_retarget_smooth_legs as runner
    from holosoma_retargeting.examples.robot_retarget_persistent_anchors import PersistentAnchorRetargetingConfig
    from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage

    cfg = PersistentAnchorRetargetingConfig(task_type="robot_only", data_format="lafan", task_name="toy", save_dir=tmp_path)
    original = cfg.retargeter
    factory = runner.robot_retarget.InteractionMeshRetargeter
    calls = []

    def main(current):
        selected = runner.robot_retarget.InteractionMeshRetargeter
        calls.append(current)
        if len(calls) == 1:
            assert selected is OriginalOmniStage
            assert current.retargeter.self_collision == original.self_collision
            assert not current.retargeter.balance.enable
            current.save_dir.mkdir(parents=True)
            np.savez(current.save_dir / "toy.npz", qpos=np.zeros((5, 9)), human_joints=np.zeros((5, 22, 3)))
        else:
            assert selected.func is pa.PersistentAnchorRetargeter
            assert selected.keywords["anchor_config"] is cfg.anchor
            assert current.resume_retargeted == tmp_path / "omni_original" / "toy.npz"

    monkeypatch.setattr(runner.robot_retarget, "main", main)
    runner.run(cfg, balance_retargeter_class=partial(pa.PersistentAnchorRetargeter, anchor_config=cfg.anchor))
    assert len(calls) == 2 and cfg.retargeter is original
    assert runner.robot_retarget.InteractionMeshRetargeter is factory
