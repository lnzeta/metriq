"""Official public API for metriq.

The public surface is the :func:`metriq.metrics` factory and the methods of
:class:`~metriq.api.metrics.Metrics`; module-level metric functions are
internal implementation details.
"""

from __future__ import annotations

from metriq.api.batch import batch
from metriq.api.benchmark import BenchmarkMetrics
from metriq.api.drawdown import Drawdown, DrawdownDetail, DrawdownDuration
from metriq.api.metrics import Metrics, MetricsResult, metrics
from metriq.core.batch import BatchMetrics
from metriq.core.benchmark import BattingAverage, RiskDecomposition
from metriq.core.drawdown import DrawdownEpisodes, DrawdownSummary
from metriq.core.inference import (
    MinimumTrackRecordLength,
    SharpeConfidenceInterval,
    SharpeDifferenceTest,
)
from metriq.core.periods import LookbackReturns, PeriodSeries, ReturnTable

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
