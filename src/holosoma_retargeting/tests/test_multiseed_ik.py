"""Independent budgets and first accepted seed must determine current-frame IK."""

import numpy as np
import pytest
import test_contact_velocity as helpers
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.balance_persistent_anchors import PersistentAnchorRetargeter


def setup_robot(tmp_path):
    old, _ = helpers.make_robot(tmp_path)
    r = OmniHeight10mmMultiSeedRetargeter(old.task_constants, None, balance=old.balance)
    q = np.array([0., 0, .7, 1, 0, 0, 0, 0, 0])
    r._rate_baseline = np.tile(q, (2, 1))
    r._rate_baseline[1, 0] = .1
    r._rate_active = True
    return r, q


def test_first_failed_seed_does_not_consume_next_seed_budget(tmp_path, monkeypatch):
    r, q = setup_robot(tmp_path)
    attempts = []

    def solve(self, **kwargs):
        attempts.append((kwargs['n_iter'], kwargs['q_n'][0], self._adaptive_solve_count))
        if len(attempts) == 1:
            self._adaptive_solve_count += 10
            raise RuntimeError('infeasible')
        self._adaptive_solve_count += 3
        return kwargs['q_n'], 1.

    monkeypatch.setattr(PersistentAnchorRetargeter, 'iterate', solve)
    pose, _ = r.iterate(q_n=q.copy(), q_t_last=q, frame_idx=1, n_iter=10)
    assert len(attempts) == 2  # Do not test .25 or 0 after .5 succeeds.
    assert attempts == [(10, .1, 0), (10, .05, 0)]
    assert pose[0] == pytest.approx(.05)
    assert r._seed_trial_records == [(1, 1., 'rejected', 10), (1, .5, 'accepted', 3)]
    assert r._seed_metadata()['balance_seed_ik_budget'] == 10


def test_all_four_seeds_get_ten_attempts_when_none_succeeds(tmp_path, monkeypatch):
    r, q = setup_robot(tmp_path)
    budgets = []

    def reject(self, **kwargs):
        budgets.append(kwargs['n_iter'])
        self._adaptive_solve_count += kwargs['n_iter']
        raise RuntimeError('infeasible')

    monkeypatch.setattr(PersistentAnchorRetargeter, 'iterate', reject)
    with pytest.raises(RuntimeError, match='10 IK iterations per seed'):
        r.iterate(q_n=q.copy(), q_t_last=q, frame_idx=1, n_iter=10)
    assert budgets == [10, 10, 10, 10]
    assert len(r._seed_trial_records) == 4


def test_successful_first_seed_stops_seed_search(tmp_path, monkeypatch):
    r, q = setup_robot(tmp_path)
    calls = []

    def accept(self, **kwargs):
        calls.append(kwargs)
        return kwargs['q_n'], 0.

    monkeypatch.setattr(PersistentAnchorRetargeter, 'iterate', accept)
    r.iterate(q_n=q.copy(), q_t_last=q, frame_idx=1, n_iter=10)
    assert len(calls) == 1
    assert r._adaptive_seed_log[-1] == (1, 1., 'accepted')
