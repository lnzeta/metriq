"""Report-only runtime benchmarks for the P0 metrics."""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

import metriq as mq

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
def prepared_pair() -> tuple[mq.Metrics, mq.Metrics]:
    """Return deterministic five-year strategy and benchmark series."""
    rng = np.random.default_rng(20241204)
    returns = rng.normal(0.0004, 0.009, _N_OBS)
    benchmark = rng.normal(0.0002, 0.008, _N_OBS)
    dates = np.arange(_N_OBS).astype("datetime64[D]").astype("datetime64[ns]")
    return (
        mq.metrics(returns, dates=dates, kind="returns"),
        mq.metrics(benchmark, dates=dates, kind="returns"),
    )


def test_p0_benchmark_metrics_runtime(prepared_pair: tuple[mq.Metrics, mq.Metrics]) -> None:
    """Report tracking error, active premium, and M-squared timings."""
    prepared, benchmark = prepared_pair
    metrics = prepared.compare(benchmark)
    cases = {
        "tracking_error": metrics.tracking_error,
        "active_premium": metrics.active_premium,
        "m_squared": metrics.m_squared,
        "m_squared_mean": lambda: metrics.m_squared(return_basis="mean"),
        "m_squared_sortino": lambda: metrics.m_squared(sortino=True),
        "benchmark_metrics_chain": lambda: (
            metrics.tracking_error(),
            metrics.active_premium(),
            metrics.m_squared(),
        ),
    }
    for name, workload in cases.items():
        print(f"{name}: {_median_seconds(workload) * 1000:.3f} ms")


def test_p0_drawdown_and_mintrl_runtime(
    prepared_pair: tuple[mq.Metrics, mq.Metrics],
) -> None:
    """Report current-drawdown and minimum-track-record-length timings."""
    prepared, _ = prepared_pair
    drawdown = prepared.drawdown()
    cases = {
        "drawdown_duration": drawdown.duration,
        "drawdown_aggregates": lambda: (
            drawdown.avg_time_to_trough_days(),
            drawdown.avg_recovery_days(),
            drawdown.avg_underwater_days(),
            drawdown.max_recovery_days(),
            drawdown.longest_underwater_days(),
        ),
        "minimum_track_record_length": prepared.minimum_track_record_length,
        "minimum_track_record_length_ignored_moments": lambda: prepared.minimum_track_record_length(
            include_skewness=False,
            include_kurtosis=False,
        ),
    }
    for name, workload in cases.items():
        print(f"{name}: {_median_seconds(workload) * 1000:.3f} ms")
