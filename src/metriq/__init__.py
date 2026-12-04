"""Fast, numpy-first financial performance statistics.

Build a validated series with :func:`metriq.metrics` and read every statistic
through its methods::

    metrics = metriq.metrics(prices, dates=dates, kind="prices")
    metrics.sharpe()

pandas is optional and imported only when a pandas object reaches the factory.
"""

from __future__ import annotations

from importlib.metadata import version

from metriq.api import (
    BatchMetrics,
    BattingAverage,
    BenchmarkMetrics,
    Drawdown,
    DrawdownDetail,
    DrawdownDuration,
    DrawdownEpisodes,
    DrawdownSummary,
    Inputs,
    Metrics,
    MetricsResult,
    MinimumTrackRecordLength,
    SharpeConfidenceInterval,
    SharpeDifferenceTest,
    batch,
    metrics,
)

__all__ = [
    "BatchMetrics",
    "BattingAverage",
    "BenchmarkMetrics",
    "Drawdown",
    "DrawdownDetail",
    "DrawdownDuration",
    "DrawdownEpisodes",
    "DrawdownSummary",
    "Inputs",
    "Metrics",
    "MetricsResult",
    "MinimumTrackRecordLength",
    "SharpeConfidenceInterval",
    "SharpeDifferenceTest",
    "batch",
    "metrics",
]

__version__ = version("metriq")
