"""Tests for IQM and stratified bootstrap confidence intervals."""

import numpy as np

from marl_arena.scoring import compute_score_summary, interquartile_mean


def test_iqm_trims_outliers() -> None:
    # 8 values: sorted [-1000, 10, 20, 30, 40, 50, 60, 10000]
    # Middle 50% (indices 2..6): [20, 30, 40, 50] -> mean = 35.0
    vals = np.array([10000.0, 40.0, -1000.0, 20.0, 50.0, 10.0, 60.0, 30.0])
    assert interquartile_mean(vals) == 35.0


def test_score_summary_bounds_and_determinism() -> None:
    returns = [
        [10.0, 12.0, 14.0, 16.0],
        [11.0, 13.0, 15.0, 17.0],
        [9.0, 11.0, 13.0, 15.0],
    ]
    s1 = compute_score_summary(returns, num_resamples=500, seed=7)
    s2 = compute_score_summary(returns, num_resamples=500, seed=7)
    assert s1 == s2
    assert s1.iqm_ci_low <= s1.iqm <= s1.iqm_ci_high
    assert s1.mean_ci_low <= s1.mean <= s1.mean_ci_high
    assert s1.num_copies == 3
    assert s1.episodes_per_copy == 4
    assert s1.total_episodes == 12
