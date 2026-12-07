"""Original Omni is isolated from every added balance constraint and repair mode."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import SelfCollisionConfig
from holosoma_retargeting.examples import robot_retarget_smooth_legs as runner
from holosoma_retargeting.src.balance_smooth_leg_trajectory import SmoothLegRetargeter
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage


def test_original_iteration_returns_last_omni_solution_without_added_acceptance_or_repair():
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        # Deliberately increasing costs: the old loop returns the last iterate,
        # unlike best-feasible selection added for the balance stage.
        return np.array([len(calls), 0., 0.]), float(len(calls))

    def added_check(*args, **kwargs):
        pytest.fail("Added balance acceptance must not run in original Omni")

    r = SimpleNamespace(q_a_indices=np.arange(3), solve_single_iteration=solve,
                        _self_collision_enabled=True, _support_hull_minimum_length=.1,
                        _ik_feasibility_restoration=True, _configuration_kinematic_violation=added_check)
    pose, cost = OriginalOmniStage.iterate(
        r, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros((0, 3)), [], np.empty((0, 3)),
        {}, n_iter=3, frame_idx=1473,
    )
    assert pose[0] == cost == 3
    assert len(calls) == 3 and all(c["frame_idx"] == 1473 for c in calls)
    for call in calls:
        assert not set(call) & {"balance_target", "leg_motion_target", "feasibility_reference", "constraint_margins"}


def test_original_iteration_keeps_original_solver_failure_behavior():
    r = SimpleNamespace(q_a_indices=np.arange(3))
    r.solve_single_iteration = lambda **kw: (_ for _ in ()).throw(RuntimeError("original infeasible"))
    with pytest.raises(RuntimeError, match="original infeasible"):
        OriginalOmniStage.iterate(r, np.zeros(3), np.zeros(3), np.zeros(3),
                                 np.zeros((0, 3)), [], np.empty((0, 3)), {}, n_iter=10)


def make_config(tmp_path):
    cfg = runner.SmoothLegRetargetingConfig(task_type="robot_only", data_format="lafan",
                                          task_name="test", save_dir=tmp_path)
    custom = SelfCollisionConfig(enable=False, pairs=[("left_elbow_link", "left_knee_link")])
    cfg.retargeter = replace(cfg.retargeter, self_collision=custom,
                             balance=replace(cfg.retargeter.balance, fps=50))
    return cfg


def write_nominal(current):
    current.save_dir.mkdir(parents=True, exist_ok=True)
    qpos = np.arange(5 * 36).reshape(5, 36) / 1000
    human = np.arange(5 * 22 * 3).reshape(5, 22, 3) / 100
    path = current.save_dir / f"{current.task_name}.npz"
    np.savez(path, qpos=qpos, human_joints=human, fps=30., cost=.5)
    return path, qpos, human


@pytest.mark.parametrize("fail_balance", [False, True])
def test_two_instances_keep_original_config_and_exact_nominal_poses(tmp_path, monkeypatch, fail_balance):
    cfg = make_config(tmp_path)
    original_config = cfg.retargeter
    factory = runner.robot_retarget.InteractionMeshRetargeter
    calls = []
    baseline = {}

    def main(current):
        calls.append(current)
        if len(calls) == 1:
            assert runner.robot_retarget.InteractionMeshRetargeter is OriginalOmniStage
            assert not current.retargeter.balance.enable and current.resume_retargeted is None
            assert current.retargeter.self_collision == original_config.self_collision
            assert current.retargeter.smooth_weight == original_config.smooth_weight
            path, qpos, human = write_nominal(current)
            baseline.update(path=path, qpos=qpos, human=human)
        else:
            selected = runner.robot_retarget.InteractionMeshRetargeter
            assert isinstance(selected, partial) and selected.func is SmoothLegRetargeter
            assert current.retargeter.balance.enable and current.retargeter.self_collision.enable
            assert len(current.retargeter.self_collision.pairs) == 37
            assert current.resume_retargeted == baseline["path"]
            with np.load(current.resume_retargeted, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["qpos"], baseline["qpos"])
                np.testing.assert_array_equal(saved["human_joints"], baseline["human"])
                assert saved["fps"].item() == 50 and saved["original_omni_stage"].item()
            if fail_balance:
                raise RuntimeError("balance failed independently")

    monkeypatch.setattr(runner.robot_retarget, "main", main)
    if fail_balance:
        with pytest.raises(RuntimeError, match="independently"):
            runner.run(cfg)
    else:
        runner.run(cfg)
    assert len(calls) == 2 and baseline["path"].exists()
    assert cfg.retargeter is original_config and cfg.resume_retargeted is None
    assert runner.robot_retarget.InteractionMeshRetargeter is factory


def test_explicit_resume_never_reruns_original_under_added_constraints(tmp_path, monkeypatch):
    cfg = make_config(tmp_path)
    checkpoint, qpos, _ = write_nominal(cfg)
    cfg.resume_retargeted = checkpoint
    calls = []

    def main(current):
        calls.append(current)
        assert current.retargeter.balance.enable and current.resume_retargeted == checkpoint
        assert runner.robot_retarget.InteractionMeshRetargeter.func is SmoothLegRetargeter

    monkeypatch.setattr(runner.robot_retarget, "main", main)
    runner.run(cfg)
    assert len(calls) == 1
    with np.load(checkpoint) as saved:
        np.testing.assert_array_equal(saved["qpos"], qpos)


def test_balance_class_requires_nominal_input_and_never_scans_it_to_trigger_nominal_rebuild(monkeypatch):
    calls = []

    def core(self, *args, **kwargs):
        calls.append(kwargs["initial_motion"])
        return "balance from checkpoint"

    monkeypatch.setattr(InteractionMeshRetargeter, "retarget_motion", core)
    qpos = np.zeros((5, 36))
    # Bind through the actual subclass so super() receives the right type.
    r = object.__new__(SmoothLegRetargeter)
    r._configuration_kinematic_violation = lambda *a, **kw: pytest.fail("Nominal rebuild is forbidden")
    assert r.retarget_motion(initial_motion=qpos) == "balance from checkpoint"
    assert calls[0] is qpos
    with pytest.raises(ValueError, match="requires saved nominal"):
        r.retarget_motion()
