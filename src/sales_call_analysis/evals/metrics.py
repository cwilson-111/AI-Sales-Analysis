"""Ranking, calibration and consistency metrics, in numpy.

Scores are close likelihoods as probabilities in [0, 1]; labels are 0/1.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _arrays(scores: ArrayLike, labels: ArrayLike) -> tuple[FloatArray, NDArray[np.int64]]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and labels must be 1-D arrays of the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    return s, y


def midranks(values: ArrayLike) -> FloatArray:
    """1-based ranks; tied values share the average of their ranks."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    sorted_v = v[order]
    ranks = np.empty(len(v), dtype=np.float64)
    # Start of each run of equal values in sorted order.
    starts = np.flatnonzero(np.r_[True, sorted_v[1:] != sorted_v[:-1]])
    ends = np.r_[starts[1:], len(v)]
    for start, end in zip(starts, ends, strict=True):
        ranks[order[start:end]] = (start + 1 + end) / 2
    return ranks


def roc_auc(scores: ArrayLike, labels: ArrayLike) -> float:
    """Area under the ROC curve: the chance a random won call scores above a
    random lost one, counting ties as half (Mann-Whitney U / (n1 * n0))."""
    s, y = _arrays(scores, labels)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both won and lost calls")
    rank_sum = float(midranks(s)[y == 1].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def brier(probs: ArrayLike, labels: ArrayLike) -> float:
    """Mean squared error of the probabilities (0 is perfect; always 0.5
    scores 0.25)."""
    p, y = _arrays(probs, labels)
    return float(np.mean((p - y) ** 2))


@dataclass(frozen=True)
class Bin:
    low: float
    high: float
    n: int
    mean_predicted: float  # nan when empty
    observed_rate: float  # nan when empty


def reliability(probs: ArrayLike, labels: ArrayLike, bins: int = 10) -> list[Bin]:
    """Equal-width bins [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]; 1.0 goes in the
    last bin. For each: how many calls, their mean predicted probability and
    the share that were actually won."""
    p, y = _arrays(probs, labels)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be in [0, 1]")
    # The epsilon keeps 0.7 (stored as 0.69999...) in the 0.7 bin.
    index = np.minimum(np.floor(p * bins + 1e-9).astype(np.int64), bins - 1)
    out = []
    for b in range(bins):
        mask = index == b
        n = int(mask.sum())
        out.append(
            Bin(
                low=b / bins,
                high=(b + 1) / bins,
                n=n,
                mean_predicted=float(p[mask].mean()) if n else float("nan"),
                observed_rate=float(y[mask].mean()) if n else float("nan"),
            )
        )
    return out


def ece(probs: ArrayLike, labels: ArrayLike, bins: int = 10) -> float:
    """Expected calibration error: the n-weighted mean gap between predicted
    probability and observed win rate over the reliability bins."""
    table = reliability(probs, labels, bins)
    total = sum(b.n for b in table)
    return float(sum(b.n / total * abs(b.mean_predicted - b.observed_rate) for b in table if b.n))


Statistic = Callable[[FloatArray, NDArray[np.int64]], float]


def bootstrap_ci(
    statistic: Statistic,
    scores: ArrayLike,
    labels: ArrayLike,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval for statistic(scores, labels).

    Resamples won and lost calls separately (stratified), so every resample
    keeps the sample's won/lost counts and AUC is always defined. The same
    seed gives the same interval.
    """
    s, y = _arrays(scores, labels)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("bootstrap needs both won and lost calls")
    values = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos, size=len(pos), replace=True),
                rng.choice(neg, size=len(neg), replace=True),
            ]
        )
        values[i] = statistic(s[idx], y[idx])
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


@dataclass(frozen=True)
class Spread:
    """How much one call's repeated scores disagree."""

    std: float  # population standard deviation (ddof=0)
    range: float  # max - min


def spread(values: Sequence[float]) -> Spread:
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        raise ValueError("spread needs at least two repeats")
    return Spread(std=float(np.std(v)), range=float(np.ptp(v)))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default), nan when empty."""
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))
