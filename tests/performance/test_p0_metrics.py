"""Report-only runtime benchmarks for the P0 metrics."""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

import metriq as fs

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.performance

_N_OBS = 5 * 252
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


@pytest.fixture(scope="module")
def prepared_pair() -> tuple[fs.Prepared, fs.Prepared]:
    """Return deterministic five-year strategy and benchmark series."""
    rng = np.random.default_rng(20241204)
    returns = rng.normal(0.0004, 0.009, _N_OBS)
    benchmark = rng.normal(0.0002, 0.008, _N_OBS)
    dates = np.arange(_N_OBS).astype("datetime64[D]").astype("datetime64[ns]")
    return (
        fs.prepare(returns, dates=dates, kind="returns"),
        fs.prepare(benchmark, dates=dates, kind="returns"),
    )


def test_p0_benchmark_metrics_runtime(prepared_pair: tuple[fs.Prepared, fs.Prepared]) -> None:
    """Report tracking error, active premium, and M-squared timings."""
    prepared, benchmark = prepared_pair
    cases = {
        "tracking_error": lambda: fs.tracking_error(prepared, benchmark),
        "active_premium": lambda: fs.active_premium(prepared, benchmark),
        "m_squared": lambda: fs.m_squared(prepared, benchmark),
        "m_squared_mean_sample": lambda: fs.m_squared(
            prepared, benchmark, return_basis="mean", ddof=1
        ),
        "m_squared_sortino": lambda: fs.m_squared(prepared, benchmark, sortino=True),
        "benchmark_metrics_chain": lambda: (
            prepared.compare(benchmark).tracking_error,
            prepared.compare(benchmark).active_premium,
            prepared.compare(benchmark).m_squared,
        ),
    }
    for name, workload in cases.items():
        print(f"{name}: {_median_seconds(workload) * 1000:.3f} ms")


def test_p0_drawdown_and_mintrl_runtime(
    prepared_pair: tuple[fs.Prepared, fs.Prepared],
) -> None:
    """Report current-drawdown and minimum-track-record-length timings."""
    prepared, _ = prepared_pair
    drawdown = prepared.drawdown()
    cases = {
        "drawdown_duration": lambda: drawdown.duration,
        "drawdown_aggregates": lambda: (
            drawdown.avg_time_to_trough_days,
            drawdown.avg_recovery_days,
            drawdown.avg_underwater_days,
            drawdown.max_recovery_days,
            drawdown.longest_underwater_days,
        ),
        "minimum_track_record_length": lambda: fs.minimum_track_record_length(prepared),
        "minimum_track_record_length_ignored_moments": lambda: fs.minimum_track_record_length(
            prepared,
            include_skewness=False,
            include_kurtosis=False,
        ),
    }
    for name, workload in cases.items():
        print(f"{name}: {_median_seconds(workload) * 1000:.3f} ms")
