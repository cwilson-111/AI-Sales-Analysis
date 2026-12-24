"""Tells the voices apart in a process of its own.

The library holds Python's global lock while it works, up to a minute on a long
call. In the same process the page would get no answers during that time.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import cache
from pathlib import Path

from ..speakers import Segment, SherpaDiarizer


@cache
def _diarizer(model_dir: Path) -> SherpaDiarizer:
    return SherpaDiarizer(model_dir)  # kept, so its models load once


def _segments(model_dir: Path, path: Path) -> list[Segment]:
    return _diarizer(model_dir).segments(path)


class SeparateDiarizer:
    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir
        self._pool: ProcessPoolExecutor | None = None

    def segments(self, path: Path) -> list[Segment]:
        if self._pool is None:
            context = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(max_workers=1, mp_context=context)
        try:
            return self._pool.submit(_segments, self._model_dir, path).result()
        except BrokenProcessPool:
            self._pool = None  # the next call gets a new process
            raise
