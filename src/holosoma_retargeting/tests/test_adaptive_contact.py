"""Adaptive seeds and relaxed correction costs must preserve physical acceptance."""

from dataclasses import replace

import cvxpy as cp
import numpy as np
import pytest
import test_contact_velocity as old_tests
from holosoma_retargeting.src.balance import BalanceTarget
from holosoma_retargeting.src.balance_adaptive_contact import (
    AdaptiveContactConfig,
    AdaptiveContactRetargeter,
    blend_seed,
)
from holosoma_retargeting.src.balance_persistent_anchors import PersistentAnchorRetargeter, anchored_pose_errors


def make_adaptive(tmp_path):
    old, mapping = old_tests.make_robot(tmp_path)
    return AdaptiveContactRetargeter(old.task_constants, None, balance=old.balance), mapping


def setup_rates(r):
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    r._rate_baseline = np.tile(q, (2, 1))
    _, r._rate_nominal_feet = r._balance_kinematics.trajectory(r._rate_baseline)
    r._rate_previous = q.copy()
    r._rate_active = True
    return q


def test_xy_anchor_allows_turn_but_never_translation():
    feet = np.array([[-.1, -.04, 0], [-.1, .04, 0], [.1, -.04, 0], [.1, .04, 0]])
    target = BalanceTarget(None, feet, [True, False], fixed_stance_center=True, stance_center_xy_only=True)
    angle = .3
    turned = feet @ np.array([[np.cos(angle), -np.sin(angle), 0],
                              [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    assert anchored_pose_errors(turned, feet, np.zeros(4), target)['anchor'] < 1e-12
    assert anchored_pose_errors(turned, feet, np.zeros(4), target)['marker_xy'] == 0
    assert anchored_pose_errors(turned + [.02, 0, 0], feet, np.zeros(4), target)['anchor'] > .019


def test_seed_skips_out_of_limit_increment_and_preserves_previous(tmp_path, monkeypatch):
    r, _ = make_adaptive(tmp_path)
    q = setup_rates(r)
    q[7] = -1.
    r._rate_baseline[1, 7] = -.2
    before = q.copy()
    captured = []

    def capture(self, **kwargs):
        captured.append(kwargs['q_n'])
        return kwargs['q_n'], 0.

    monkeypatch.setattr(PersistentAnchorRetargeter, 'iterate', capture)
    r.iterate(q_n=q.copy(), q_t_last=q, frame_idx=1, n_iter=10)
    assert len(captured) == 1
    assert r._adaptive_seed_log[-1] == (1, 0., 'accepted')
    np.testing.assert_array_equal(q, before)


def test_seed_retries_share_ten_solve_budget(tmp_path, monkeypatch):
    r, _ = make_adaptive(tmp_path)
    q = setup_rates(r)
    r._rate_baseline[1, 0] = .1
    budgets = []

    def reject(self, **kwargs):
        budgets.append(kwargs['n_iter'])
        self._adaptive_solve_count += 3
        raise RuntimeError('infeasible')

    monkeypatch.setattr(PersistentAnchorRetargeter, 'iterate', reject)
    with pytest.raises(RuntimeError, match='exhausted 10'):
        r.iterate(q_n=q.copy(), q_t_last=q, frame_idx=1, n_iter=10)
    # The fake solver consumes 3 per call, so cap the last call at its remaining 1.
    assert budgets == [10, 7, 4, 1]


def test_large_root_correction_is_soft_but_actual_foot_snap_is_hard(tmp_path):
    r, _ = make_adaptive(tmp_path)
    q = setup_rates(r)
    # Fast original root change sets a remote correction reference, but staying
    # in place is physically feasible and must no longer violate a hard box.
    r._rate_baseline[1, 0] = .2
    _, r._rate_nominal_feet = r._balance_kinematics.trajectory(r._rate_baseline)
    dq = cp.Variable(r.nq)
    constraints = r._rate_constraints(1, q, dq)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(dq)), constraints)
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == cp.OPTIMAL
    assert max(r._rate_errors(q, q, 1).values()) <= 0
    snap = q.copy()
    snap[0] += .3
    assert r._rate_errors(snap, q, 1)['left_foot_velocity'] > 0
    assert r._additional_pose_violation(snap, q, 1) > 0
    assert r._support_hull_minimum_length == 0


def test_source_horizontal_threshold_is_metres_per_second(tmp_path):
    r, _ = make_adaptive(tmp_path)
    r.adaptive_contact = replace(r.adaptive_contact, contact_mode="ground_confirmed")
    toes = np.zeros((5, 2, 3))
    toes[:, 1, 0] = np.arange(5) * .001  # 1 mm/frame = 3 cm/s, not 0.1 cm/s.
    contacts, info = r._estimate_contacts(np.ones((5, 2), bool), toes,
                                         np.zeros((5, 8, 3)), np.repeat([0, 1], 4),
                                         30., 0., r.contact_velocity)
    assert contacts[:, 0].all() and not contacts[:, 1].any()
    np.testing.assert_allclose(info['source_horizontal_speed'][:, 1], .03)


def test_default_reuses_omni_schedule_without_extra_speed_or_height_filter(tmp_path):
    r, _ = make_adaptive(tmp_path)
    source = np.array([[False, False], [True, False], [False, True], [True, True], [False, False]])
    toes = np.ones((5, 2, 3))
    toes[:, :, 0] += np.arange(5)[:, None] * .005  # Omni accepts 5 mm/frame, old 1 cm/s filter rejects.
    result, _ = r._estimate_contacts(source, toes, np.ones((5, 8, 3)), np.repeat([0, 1], 4),
                                    30., 0., r.contact_velocity)
    np.testing.assert_array_equal(result, source)
    # Even a single-frame source flag survives; the original detector has no min duration filter.
    np.testing.assert_array_equal(r._current_support_contacts(np.ones((8, 3)), source[1]), source[1])
    result[1, 0] = False
    assert source[1, 0]  # Never mutate the caller's schedule.


def test_omni_hull_contact_cannot_certify_an_airborne_ik_anchor(tmp_path):
    r, _ = make_adaptive(tmp_path)
    q = setup_rates(r)
    q[2] += .2
    r._execution_hard = np.array([True, False])
    # Schedule-based hull can exist, but physical anchor acceptance stays separate.
    _, feet = r._balance_kinematics.forward(q)
    assert r._current_support_contacts(feet, r._execution_hard)[0]
    assert np.isinf(r._additional_pose_violation(q, q, 1))


def test_quaternion_seed_is_normalized_and_hemisphere_invariant():
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    ref = q.copy()
    ref[3:7] = [-np.cos(.2), 0, 0, -np.sin(.2)]
    seed = blend_seed(q, ref, .5)
    assert np.linalg.norm(seed[3:7]) == pytest.approx(1.)
    assert abs(seed[3]) == pytest.approx(np.cos(.1))


@pytest.mark.parametrize('flight', [False, True])
def test_real_adaptive_ik_contact_and_handoff(tmp_path, monkeypatch, flight):
    original_factory = old_tests.make_robot

    def factory(path):
        old, mapping = original_factory(path)
        r = AdaptiveContactRetargeter(old.task_constants, None, balance=old.balance)
        # Existing fixture manually fills contact info rather than estimating it.
        original_pass = r._smooth_leg_pass

        def run_pass(*args, **kwargs):
            r._rate_contact_info['source_horizontal_speed'] = np.zeros((7, 2))
            return original_pass(*args, **kwargs)

        r._smooth_leg_pass = run_pass
        return r, mapping

    monkeypatch.setattr(old_tests, 'make_robot', factory)
    old_tests.test_real_final_ik_and_inactive_paths_obey_frame_rates(tmp_path, monkeypatch, flight)


@pytest.mark.parametrize('kwargs', [dict(foot_velocity_margin=0), dict(joint_correction_weight=-1),
                                   dict(seed_alphas=(1., .5, .6, 0.)), dict(seed_alphas=(1.,))])
def test_invalid_adaptive_config(kwargs):
    with pytest.raises(ValueError):
        replace(AdaptiveContactConfig(), **kwargs)
