"""Statistical scoring: IQM, mean, median, and stratified bootstrap 95% CIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np


def interquartile_mean(values: np.ndarray) -> float:
    """Compute the 25% trimmed mean (IQM) following Agarwal et al. (rliable)."""
    arr = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute IQM of empty array")
    if n < 4:
        return float(np.mean(arr))

    lower_idx = int(np.floor(0.25 * n))
    upper_idx = int(np.ceil(0.75 * n))
    if upper_idx <= lower_idx:
        return float(np.mean(arr))
    return float(np.mean(arr[lower_idx:upper_idx]))


def stratified_bootstrap_ci(
    returns_by_copy: list[list[float]],
    stat_fn: Callable[[np.ndarray], float],
    num_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Stratified bootstrap confidence interval over copies and episodes."""
    if not returns_by_copy or any(len(c) == 0 for c in returns_by_copy):
        raise ValueError("returns_by_copy must be non-empty with non-empty episodes")

    rng = np.random.default_rng(seed)
    copies = [np.asarray(c, dtype=np.float64) for c in returns_by_copy]
    num_copies = len(copies)

    samples = np.empty(num_resamples, dtype=np.float64)
    for i in range(num_resamples):
        if num_copies > 1:
            copy_indices = rng.integers(0, num_copies, size=num_copies)
        else:
            copy_indices = np.zeros(1, dtype=np.int64)

        drawn: list[np.ndarray] = []
        for c_idx in copy_indices:
            ep_arr = copies[int(c_idx)]
            ep_idx = rng.integers(0, ep_arr.size, size=ep_arr.size)
            drawn.append(ep_arr[ep_idx])
        samples[i] = stat_fn(np.concatenate(drawn))

    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


@dataclass(frozen=True)
class ScoreSummary:
    """Aggregate metrics and bootstrap 95% confidence intervals."""

    iqm: float
    iqm_ci_low: float
    iqm_ci_high: float
    mean: float
    mean_ci_low: float
    mean_ci_high: float
    median: float
    median_ci_low: float
    median_ci_high: float
    std: float
    min_return: float
    max_return: float
    num_copies: int
    episodes_per_copy: int
    total_episodes: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_score_summary(
    returns_by_copy: list[list[float]],
    num_resamples: int = 2000,
    seed: int = 0,
) -> ScoreSummary:
    """Compute IQM, mean, median, and stratified bootstrap 95% CIs."""
    flat = np.concatenate([np.asarray(c, dtype=np.float64) for c in returns_by_copy])
    iqm = interquartile_mean(flat)
    mean = float(np.mean(flat))
    median = float(np.median(flat))

    iqm_lo, iqm_hi = stratified_bootstrap_ci(
        returns_by_copy, interquartile_mean, num_resamples=num_resamples, seed=seed
    )
    mean_lo, mean_hi = stratified_bootstrap_ci(
        returns_by_copy, lambda x: float(np.mean(x)), num_resamples=num_resamples, seed=seed + 1
    )
    med_lo, med_hi = stratified_bootstrap_ci(
        returns_by_copy, lambda x: float(np.median(x)), num_resamples=num_resamples, seed=seed + 2
    )

    return ScoreSummary(
        iqm=iqm,
        iqm_ci_low=iqm_lo,
        iqm_ci_high=iqm_hi,
        mean=mean,
        mean_ci_low=mean_lo,
        mean_ci_high=mean_hi,
        median=median,
        median_ci_low=med_lo,
        median_ci_high=med_hi,
        std=float(np.std(flat)),
        min_return=float(np.min(flat)),
        max_return=float(np.max(flat)),
        num_copies=len(returns_by_copy),
        episodes_per_copy=len(returns_by_copy[0]),
        total_episodes=int(flat.size),
    )
