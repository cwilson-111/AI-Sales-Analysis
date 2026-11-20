import itertools
import math

import numpy as np
import pytest

from sales_call_analysis.evals import metrics


def brute_force_auc(scores, labels):
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg))
    return wins / (len(pos) * len(neg))


def test_midranks_share_ranks_on_ties():
    assert metrics.midranks([3, 1, 3, 2]).tolist() == [3.5, 1.0, 3.5, 2.0]


def test_auc_counts_ties_as_half():
    # Pairs (won, lost): 0.4>0.1, 0.4=0.4 (half), 0.8>0.1, 0.8>0.4 -> 3.5 / 4.
    assert metrics.roc_auc([0.1, 0.4, 0.4, 0.8], [0, 0, 1, 1]) == pytest.approx(0.875)


def test_auc_extremes():
    assert metrics.roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert metrics.roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert metrics.roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0


def test_auc_matches_pairwise_count_on_scores_with_many_ties():
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 5, size=40) * 10  # coarse, like the model's round numbers
    labels = rng.integers(0, 2, size=40)
    assert metrics.roc_auc(scores, labels) == pytest.approx(brute_force_auc(scores, labels))


def test_auc_needs_both_classes():
    with pytest.raises(ValueError):
        metrics.roc_auc([0.1, 0.2], [1, 1])


def test_brier():
    # (0.1^2 + 0.2^2 + 0.5^2) / 3
    assert metrics.brier([0.9, 0.2, 0.5], [1, 0, 1]) == pytest.approx(0.1)
    assert metrics.brier([0.5] * 4, [0, 1, 0, 1]) == pytest.approx(0.25)


def test_ece_and_reliability_table():
    probs = [0.05, 0.15, 0.15, 0.95]
    labels = [0, 1, 0, 1]
    table = metrics.reliability(probs, labels)
    filled = [(b.low, b.n, b.mean_predicted, b.observed_rate) for b in table if b.n]
    assert filled == [
        (0.0, 1, pytest.approx(0.05), 0.0),
        (0.1, 2, pytest.approx(0.15), 0.5),
        (0.9, 1, pytest.approx(0.95), 1.0),
    ]
    # (1 * 0.05 + 2 * 0.35 + 1 * 0.05) / 4
    assert metrics.ece(probs, labels) == pytest.approx(0.2)
    assert math.isnan(table[5].observed_rate)


def test_bin_edges():
    # 0.7 is stored as 0.6999..., and 1.0 belongs to the last bin.
    table = metrics.reliability([0.7, 1.0, 0.1, 0.0], [1, 1, 0, 0])
    assert [b.n for b in table] == [1, 1, 0, 0, 0, 0, 0, 1, 0, 1]


def test_bootstrap_ci_is_reproducible_and_brackets_the_estimate():
    rng = np.random.default_rng(7)
    labels = np.array([0, 1] * 30)
    scores = labels * 0.3 + rng.random(60)
    first = metrics.bootstrap_ci(metrics.roc_auc, scores, labels, n_boot=500, seed=3)
    again = metrics.bootstrap_ci(metrics.roc_auc, scores, labels, n_boot=500, seed=3)
    other = metrics.bootstrap_ci(metrics.roc_auc, scores, labels, n_boot=500, seed=4)
    assert first == again
    assert first != other
    low, high = first
    assert low < metrics.roc_auc(scores, labels) < high
    assert 0.0 <= low < high <= 1.0


def test_bootstrap_keeps_class_counts():
    seen = []

    def count_won(s, y):
        seen.append((int(y.sum()), len(y)))
        return 0.0

    metrics.bootstrap_ci(count_won, [0.1, 0.2, 0.3], [1, 0, 0], n_boot=50, seed=0)
    assert set(seen) == {(1, 3)}


def test_spread():
    s = metrics.spread([70, 85, 70])
    assert s.std == pytest.approx(math.sqrt(50))
    assert s.range == 15
    assert metrics.spread([60, 60]).std == 0
    with pytest.raises(ValueError):
        metrics.spread([60])


def test_percentile():
    assert metrics.percentile([1, 2, 3, 4], 50) == 2.5
    assert metrics.percentile([0, 10], 95) == pytest.approx(9.5)
    assert math.isnan(metrics.percentile([], 50))
