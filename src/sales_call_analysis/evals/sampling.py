"""Seeded sample selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np

T = TypeVar("T")


def balanced_sample(
    items: Sequence[T], n: int, seed: int, outcome: Callable[[T], int], key: Callable[[T], str]
) -> list[T]:
    """n items, half won and half lost, alternating won/lost.

    Each class is sorted by `key` and shuffled with `seed`, and the first n/2
    of each are taken, so a larger n with the same seed contains every item of
    a smaller one, and any prefix of the result stays balanced (an
    interrupted run is still a usable sample).
    """
    if n < 2 or n % 2:
        raise ValueError("n must be an even number >= 2")
    rng = np.random.default_rng(seed)
    classes = []
    for label in (1, 0):
        pool = sorted((item for item in items if outcome(item) == label), key=key)
        if len(pool) < n // 2:
            raise ValueError(f"only {len(pool)} items with outcome {label}, need {n // 2}")
        order = rng.permutation(len(pool))[: n // 2]
        classes.append([pool[i] for i in order])
    won, lost = classes
    return [item for pair in zip(won, lost, strict=True) for item in pair]


def random_subset(items: Sequence[T], n: int | None, seed: int) -> list[T]:
    """n items drawn without replacement in seeded order (all of them, in file
    order, when n is None). Keeps the file's own won/lost ratio."""
    if n is None or n >= len(items):
        return list(items)
    rng = np.random.default_rng(seed)
    return [items[i] for i in rng.permutation(len(items))[:n]]
