"""Budget, incumbent preservation and constraints of the separate IPOP search."""

import logging
from collections import Counter

import numpy as np
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance_ipop import Candidate, foot_penalty_weight, search_ipop, xcom_distance


def test_ipop_keeps_best_feasible_not_last_sample():
    cfg = BalanceConfig(max_iterations=3, ipop_population=4)
    calls = []

    def evaluate(shift):
        calls.append(shift.copy())
        if np.linalg.norm(shift) > 0.08:
            return None
        score = float(np.sum((shift - [0.04, -0.02]) ** 2))
        return Candidate(shift, score, np.sqrt(score), {"converged": False})

    best, history = search_ipop(evaluate, np.zeros(2), cfg, 42)
    assert len(history) == 3
    assert np.linalg.norm(best.shift) <= 0.08
    assert best.score <= 0.04**2 + 0.02**2
    assert all(history[k][5] >= history[k + 1][5] for k in range(len(history) - 1))
    assert len(calls) > cfg.max_iterations


def test_restarts_share_budget_and_incumbent_survives_bad_candidates():
    cfg = BalanceConfig(max_iterations=3, ipop_population=4, ipop_restart_stagnation=1)

    def evaluate(shift):
        if np.array_equal(shift, np.zeros(2)):
            return Candidate(shift.copy(), 0.0, 0.0, {"converged": False})
        return None

    best, history = search_ipop(evaluate, np.zeros(2), cfg, 42)
    np.testing.assert_array_equal(best.shift, 0)
    assert [row[1] for row in history] == [4, 8, 16]
    assert len(history) == cfg.max_iterations


def test_no_feasible_candidate_returns_none_without_fake_solution():
    cfg = BalanceConfig(max_iterations=2, ipop_population=4)
    best, history = search_ipop(lambda _: None, np.zeros(2), cfg, 42)
    assert best is None
    assert len(history) == 2


def test_only_foot_penalty_is_reduced_after_a_previous_edit():
    cfg = BalanceConfig(foot_position_weight=0.1, foot_weight_after_edit=0.2)
    assert np.isclose(foot_penalty_weight(cfg, True), 0.02)
    assert np.isclose(foot_penalty_weight(cfg, False), 0.1)
    assert cfg.balance_distance_weight == 1.0


def test_rejection_log_identifies_frame_and_stage(caplog):
    cfg = BalanceConfig(max_iterations=2, ipop_population=2)
    rejected = Counter()

    def evaluate(_):
        rejected["ik_error"] += 1

    with caplog.at_level(logging.INFO):
        best, history = search_ipop(evaluate, np.zeros(2), cfg, 42, frame=9, rejections=rejected)
    assert best is None
    assert len(history) == 2
    assert rejected["ik_error"] == 5  # Baseline plus two populations of two.
    assert "frame=9" in caplog.text
    assert "ik_error" in caplog.text


def test_search_reports_candidate_and_generation_progress():
    cfg = BalanceConfig(max_iterations=2, ipop_population=2)
    events = []
    best, history = search_ipop(
        lambda _: None,
        np.zeros(2),
        cfg,
        42,
        on_status=events.append,
    )
    assert best is None
    assert events[0]["stage"] == "baseline"
    assert len([e for e in events if e["stage"] == "candidate"]) == 4
    assert [e["generation"] for e in events if e["stage"] == "generation_done"] == [1, 2]
    assert len(history) == 2


def test_xcom_buffer_expands_region_without_moving_the_real_sole():
    polygon = np.array([[-0.1, -0.05], [0.1, -0.05], [0.1, 0.05], [-0.1, 0.05]])
    original = polygon.copy()
    assert np.isclose(xcom_distance(np.array([0.115, 0]), polygon, 0.02), 0)
    assert np.isclose(xcom_distance(np.array([0.13, 0]), polygon, 0.02), 0.01)
    assert np.isclose(xcom_distance(np.array([0.13, 0.09]), polygon, 0.02), 0.03)
    np.testing.assert_array_equal(polygon, original)
