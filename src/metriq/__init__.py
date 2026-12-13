""".. include:: ../../README.md"""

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
    LookbackReturns,
    Metrics,
    MetricsResult,
    MinimumTrackRecordLength,
    PeriodSeries,
    ReturnTable,
    RiskDecomposition,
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
    "LookbackReturns",
    "Metrics",
    "MetricsResult",
    "MinimumTrackRecordLength",
    "PeriodSeries",
    "ReturnTable",
    "RiskDecomposition",
    "SharpeConfidenceInterval",
    "SharpeDifferenceTest",
    "batch",
    "metrics",
]

__version__ = version("metriq")
