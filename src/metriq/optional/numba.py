"""Numba kernels for non-decomposable rolling statistics.

The kernels are loaded lazily by :mod:`metriq.core.rolling`.  They assume
finite observations, a full window, and no leading partial windows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

Array = Any


@njit(cache=True)
def rolling_max_drawdown_returns(values: Array, window: int) -> Array:
    """Rolling maximum drawdown for a return sample."""
    size = values.shape[0]
    result = np.full(size, np.nan)
    for index in range(window - 1, size):
        wealth = 1.0
        peak = 1.0
        worst = 0.0
        for offset in range(index - window + 1, index + 1):
            wealth *= 1.0 + values[offset]
            peak = max(peak, wealth)
            drawdown = wealth / peak - 1.0
            worst = min(worst, drawdown)
        result[index] = worst
    return result


@njit(cache=True)
def rolling_capture_arrays(
    returns: Array,
    benchmark: Array,
    window: int,
    annualization: float,
) -> Array:
    """Rolling annualized capture ratio."""
    size = returns.shape[0]
    result = np.full(size, np.nan)
    for index in range(window - 1, size):
        strategy_growth = 1.0
        benchmark_growth = 1.0
        for offset in range(index - window + 1, index + 1):
            strategy_growth *= 1.0 + returns[offset]
            benchmark_growth *= 1.0 + benchmark[offset]
        strategy_rate = strategy_growth ** (annualization / window) - 1.0
        benchmark_rate = benchmark_growth ** (annualization / window) - 1.0
        result[index] = strategy_rate / benchmark_rate
    return result


@njit(cache=True)
def rolling_cagr_returns(
    values: Array,
    window: int,
    annualization: float,
) -> Array:
    """Rolling compound annual growth rate."""
    size = values.shape[0]
    result = np.full(size, np.nan)
    for index in range(window - 1, size):
        growth = 1.0
        for offset in range(index - window + 1, index + 1):
            growth *= 1.0 + values[offset]
        result[index] = growth ** (annualization / window) - 1.0
    return result
