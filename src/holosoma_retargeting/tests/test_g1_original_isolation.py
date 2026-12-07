"""G1 nominal Omni must not inherit R1/balance initialization or solver changes."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples.robot_retarget import (
    build_retargeter_kwargs_from_config,
    create_task_constants,
    select_retargeter_class,
)
from holosoma_retargeting.src import omni_g1_frozen
from holosoma_retargeting.src.g1_original_omni import G1OriginalOmniStage
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.r1_nominal_heel import R1NominalHeelPointStage


def make_g1(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1] / 'holosoma_retargeting')
    cfg = RetargetingConfig(task_type='robot_only', robot='g1', data_format='lafan')
    constants = create_task_constants(cfg.robot_config, MotionDataConfig(data_format='lafan', robot_type='g1'),
                                      cfg.task_config, 'robot_only')
    kwargs = build_retargeter_kwargs_from_config(cfg.retargeter, constants, None, 'robot_only')
    return kwargs, OriginalOmniStage(**kwargs)


def test_snapshot_matches_recorded_original_bytes():
    path = Path(omni_g1_frozen.__file__)
    provenance = json.loads(path.with_suffix('.provenance.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == provenance['sha256']


def test_g1_factory_isolated_from_shared_solver_and_r1(monkeypatch):
    _, r = make_g1(monkeypatch)
    assert type(r) is G1OriginalOmniStage
    assert not isinstance(r, InteractionMeshRetargeter)
    assert G1OriginalOmniStage.solve_single_iteration is omni_g1_frozen.InteractionMeshRetargeter.solve_single_iteration
    assert G1OriginalOmniStage.iterate is omni_g1_frozen.InteractionMeshRetargeter.iterate
    assert type(OriginalOmniStage.__new__(R1NominalHeelPointStage)) is R1NominalHeelPointStage


def test_g1_keeps_original_initialization_instead_of_shared_root_fix(monkeypatch, tmp_path):
    _, r = make_g1(monkeypatch)
    calls = []

    def iterate(**kwargs):
        calls.append(kwargs)
        return kwargs['q_n'].copy(), 0.

    r.iterate = iterate
    q = r.robot_model.qpos0.copy()
    q[-7:] = np.arange(7) + .125
    poses = np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1))
    human = np.random.default_rng(12).normal(size=(2, len(r.demo_joints), 3))
    points = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    r.retarget_motion(human, poses, poses, points, points, [{'L_Toe': False, 'R_Toe': False}] * 2,
                      q_a_init=q, dest_res_path=tmp_path / 'g1.npz', initial_motion=None, initial_cost=np.nan)
    np.testing.assert_array_equal(calls[0]['q_n'][-7:], poses[0])
    for call in calls:
        np.testing.assert_array_equal(call['q_locked'][-7:], poses[0])
        assert not {'balance_target', 'leg_motion_target', 'feasibility_reference'} & call.keys()


def test_frozen_g1_rejects_balance_and_modified_smoothing(monkeypatch):
    kwargs, _ = make_g1(monkeypatch)
    with pytest.raises(ValueError, match='cannot enable balance'):
        OriginalOmniStage(**dict(kwargs, balance=replace(kwargs['balance'], enable=True)))
    with pytest.raises(ValueError, match='original smooth_weight'):
        OriginalOmniStage(**dict(kwargs, smooth_weight=1.))


def test_plain_omni_scripts_route_to_frozen_g1_without_changing_balance_or_r1():
    assert select_retargeter_class(InteractionMeshRetargeter, 'g1', 'robot_only', False) is G1OriginalOmniStage
    assert select_retargeter_class(InteractionMeshRetargeter, 'g1', 'robot_only', True) is InteractionMeshRetargeter
    assert select_retargeter_class(InteractionMeshRetargeter, 'r1', 'robot_only', False) is InteractionMeshRetargeter
    assert select_retargeter_class(OriginalOmniStage, 'g1', 'robot_only', False) is OriginalOmniStage


def test_nominal_g1_joint_jacobian_matches_nonlinear_fk(monkeypatch):
    _, r = make_g1(monkeypatch)
    q = r.robot_model.qpos0.copy()
    q[2] = .7
    jac, _, _ = r._calc_manipulator_jacobians(q, r.laplacian_match_links)
    joint = 7  # left hip pitch; must influence the left ankle's translation.
    key = 'LeftFoot'
    body = r.laplacian_match_links[key]
    assert np.linalg.norm(jac[key][:, joint]) > .1
    epsilon = 1e-6
    plus, minus = q.copy(), q.copy()
    plus[joint] += epsilon
    minus[joint] -= epsilon
    finite_difference = (r._get_robot_link_positions(plus, [body])[0]
                         - r._get_robot_link_positions(minus, [body])[0]) / (2 * epsilon)
    np.testing.assert_allclose(jac[key][:, joint], finite_difference, atol=1e-7)
    transform = r._build_transform_qdot_to_qvel_fast()
    np.testing.assert_array_equal(transform[6:, 7:], np.eye(29))
