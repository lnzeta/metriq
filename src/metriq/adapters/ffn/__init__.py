"""ffn 1.4.1-compatible adapter.

Importing this module registers optional pandas accessors for drop-in
compatibility.  The upstream ``ffn`` package is never imported.
"""

from metriq.adapters.ffn.core import (
    GroupStats,
    PerformanceStats,
    calc_max_drawdown,
    calc_perf_stats,
    calc_stats,
    calc_total_return,
    extend_pandas,
    to_drawdown_series,
    to_returns,
)

extend_pandas()

__all__ = [
    "GroupStats",
    "PerformanceStats",
    "calc_max_drawdown",
    "calc_perf_stats",
    "calc_stats",
    "calc_total_return",
    "extend_pandas",
    "to_drawdown_series",
    "to_returns",
]
