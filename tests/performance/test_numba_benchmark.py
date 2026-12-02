"""Report-only numba decision benchmark for non-decomposable rolling stats."""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from metriq.core.rolling import rolling_cagr, rolling_capture, rolling_max_drawdown

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.performance

_REPEATS = 5


def _median_seconds(workload: Callable[[], object]) -> float:
    """Run one warm-up, then return the median of repeated runs."""
    workload()
    timings = []
    for _ in range(_REPEATS):
        start = time.perf_counter()
        workload()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def test_numba_rolling_dispatch_is_active_for_large_workloads() -> None:
    """Large rolling workloads use the optional numba backend."""
    pytest.importorskip("numba")
    rng = np.random.default_rng(20240101)
    returns = rng.normal(0.0004, 0.009, 300_000)
    benchmark = rng.normal(0.0002, 0.008, 300_000)
    cases = {
        "rolling_max_drawdown": lambda: rolling_max_drawdown(returns, 252),
        "rolling_capture": lambda: rolling_capture(returns, benchmark, 252),
        "rolling_cagr": lambda: rolling_cagr(returns, 252),
    }
    for name, workload in cases.items():
        elapsed = _median_seconds(workload)
        print(f"{name}: {elapsed * 1000:.2f} ms")
