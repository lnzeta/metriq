"""Numba kernels for non-decomposable rolling and batch statistics.

The kernels are loaded lazily by :mod:`metriq.core.rolling` and
:mod:`metriq.core.batch`.  The rolling kernels assume finite observations, a
full window, and no leading partial windows; the batch kernels handle missing
observations per row.
"""

from __future__ import annotations

import math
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


@njit(cache=True)
def _row_moments(values: Array, rate: float) -> tuple:
    """Return raw sums, counts, and endpoints for one observation row."""
    count = 0
    total = 0.0
    excess_total = 0.0
    downside = 0.0
    minimum = np.inf
    maximum = -np.inf
    wins = 0
    nonzero = 0
    positive = 0.0
    negative = 0.0
    wealth = 1.0
    first = -1
    last = -1
    for index in range(values.shape[0]):
        value = values[index]
        if math.isnan(value):
            continue
        if first < 0:
            first = index
        last = index
        count += 1
        total += value
        excess = value - rate
        excess_total += excess
        if excess < 0.0:
            downside += excess * excess
        minimum = min(minimum, value)
        maximum = max(maximum, value)
        if value > 0.0:
            wins += 1
        if value != 0.0:
            nonzero += 1
        if value >= 0.0:
            positive += value
        else:
            negative -= value
        wealth *= 1.0 + value
    return (
        count,
        total,
        excess_total,
        downside,
        minimum,
        maximum,
        wins,
        nonzero,
        positive,
        negative,
        wealth,
        first,
        last,
    )


@njit(cache=True)
def _row_centered(values: Array, mean: float, excess_mean: float, rate: float) -> tuple:
    """Return centered second to fourth moments and the excess variance."""
    second = 0.0
    third = 0.0
    fourth = 0.0
    excess_second = 0.0
    for index in range(values.shape[0]):
        value = values[index]
        if math.isnan(value):
            continue
        deviation = value - mean
        square = deviation * deviation
        second += square
        third += square * deviation
        fourth += square * square
        excess = value - rate - excess_mean
        excess_second += excess * excess
    return second, third, fourth, excess_second


@njit(cache=True)
def _price_endpoints(values: Array) -> tuple:
    """Return the observed count, endpoints, and endpoint values of one row."""
    count = 0
    first = -1
    last = -1
    first_price = 0.0
    last_price = 0.0
    for index in range(values.shape[0]):
        value = values[index]
        if math.isnan(value):
            continue
        if first < 0:
            first = index
            first_price = value
        count += 1
        last = index
        last_price = value
    return count, first, last, first_price, last_price


@njit(cache=True)
def _row_max_drawdown_explicit(values: Array, first: int, first_price: float) -> float:
    """Return one row's maximum drawdown under the explicit baseline."""
    previous = first_price
    peak = first_price
    worst = np.inf
    for index in range(values.shape[0]):
        if index < first:
            filled = first_price
        else:
            value = values[index]
            if math.isnan(value):
                filled = previous
            else:
                filled = value
                previous = value
        peak = max(peak, filled)
        drawdown = filled / peak - 1.0
        if not np.isfinite(drawdown):
            drawdown = 0.0
        if drawdown == 0.0:
            drawdown = 0.0
        worst = min(worst, drawdown)
    return worst


@njit(cache=True)
def _row_max_drawdown_running(values: Array, first_price: float) -> float:
    """Return one row's maximum drawdown under the running-max baseline."""
    previous = first_price
    peak = np.nan
    observed = False
    worst = np.inf
    for index in range(values.shape[0]):
        value = values[index]
        if math.isnan(value):
            filled = previous
        else:
            filled = value
            previous = value
        if math.isnan(filled):
            continue
        if not observed:
            peak = filled
            observed = True
        elif filled > peak:
            peak = filled
        drawdown = filled / peak - 1.0
        worst = min(worst, drawdown)
    if not observed:
        return np.nan
    return worst


@njit(cache=True)
def _row_max_drawdown(values: Array, explicit: bool) -> float:
    """Return one row's maximum drawdown from price levels."""
    count, first, _last, first_price, _last_price = _price_endpoints(values)
    if count == 0 or first < 0:
        return np.nan
    if explicit:
        return _row_max_drawdown_explicit(values, first, first_price)
    return _row_max_drawdown_running(values, first_price)


@njit(cache=True)
def _row_returns_drawdown_explicit(values: Array) -> float:
    """Return one row's maximum drawdown from returns with a 1.0 baseline."""
    wealth = 1.0
    peak = 1.0
    worst = np.inf
    for index in range(values.shape[0]):
        value = values[index]
        if not math.isnan(value):
            wealth *= 1.0 + value
        peak = max(peak, wealth)
        drawdown = wealth / peak - 1.0
        if not np.isfinite(drawdown):
            drawdown = 0.0
        if drawdown == 0.0:
            drawdown = 0.0
        worst = min(worst, drawdown)
    return worst


@njit(cache=True)
def _row_returns_drawdown_running(values: Array) -> float:
    """Return one row's maximum drawdown from compounded returns."""
    wealth = 1.0
    peak = np.nan
    observed = False
    worst = np.inf
    for index in range(values.shape[0]):
        value = values[index]
        if not math.isnan(value):
            wealth *= 1.0 + value
        if not observed:
            peak = wealth
            observed = True
        elif wealth > peak:
            peak = wealth
        drawdown = wealth / peak - 1.0
        worst = min(worst, drawdown)
    return worst


@njit(cache=True)
def _row_max_drawdown_returns(values: Array, explicit: bool) -> float:
    """Return one row's maximum drawdown from return observations."""
    if explicit:
        return _row_returns_drawdown_explicit(values)
    return _row_returns_drawdown_running(values)


@njit(cache=True)
def _row_derived_moments(
    values: Array,
    count: int,
    mean: float,
    excess_mean: float,
    rate: float,
) -> tuple:
    """Return dispersion and shape statistics for one observation row."""
    std = np.nan
    excess_std = np.nan
    skew = np.nan
    kurtosis = np.nan
    if count < 2:
        return std, excess_std, skew, kurtosis
    second, third, fourth, excess_second = _row_centered(values, mean, excess_mean, rate)
    std = math.sqrt(second / (count - 1))
    excess_std = math.sqrt(excess_second / (count - 1))
    second = 0.0 if abs(second) < 1e-14 else second
    third = 0.0 if abs(third) < 1e-14 else third
    fourth = 0.0 if abs(fourth) < 1e-14 else fourth
    if count >= 3 and second > 0.0:
        coefficient = count * math.sqrt(count - 1.0) / (count - 2.0)
        skew = coefficient * third / second**1.5
    if count >= 4 and second > 0.0:
        numerator = count * (count + 1.0) * (count - 1.0) * fourth
        denominator = (count - 2.0) * (count - 3.0) * second * second
        adjustment = 3.0 * (count - 1.0) ** 2 / ((count - 2.0) * (count - 3.0))
        kurtosis = numerator / denominator - adjustment
    return std, excess_std, skew, kurtosis


@njit(cache=True)
def _row_ratios(
    count: int,
    wins: int,
    nonzero: int,
    positive: float,
    negative: float,
) -> tuple:
    """Return the win rate and profit factor for one observation row."""
    if count == 0:
        win_rate = np.nan
    elif nonzero == 0:
        win_rate = 0.0
    else:
        win_rate = wins / nonzero
    if negative > 0.0:
        profit_factor = positive / negative
    elif positive == 0.0:
        profit_factor = 0.0
    else:
        profit_factor = np.inf
    return win_rate, profit_factor


@njit(cache=True)
def _batch_row(
    returns_row: Array,
    prices_row: Array,
    rate: float,
    returns_kind: bool,
    explicit_baseline: bool,
) -> tuple:
    """Return every batch statistic for one series row."""
    (
        count,
        total,
        excess_total,
        downside_total,
        minimum,
        maximum,
        wins,
        nonzero,
        positive,
        negative,
        return_wealth,
        first,
        last,
    ) = _row_moments(returns_row, rate)
    if count > 0:
        mean = total / count
        excess_mean = excess_total / count
        downside = math.sqrt(downside_total / count)
        best = maximum
        worst = minimum
    else:
        mean = np.nan
        excess_mean = np.nan
        downside = np.nan
        best = np.nan
        worst = np.nan
    std, excess_std, skew, kurtosis = _row_derived_moments(
        returns_row, count, mean, excess_mean, rate
    )
    win_rate, profit_factor = _row_ratios(count, wins, nonzero, positive, negative)
    if returns_kind:
        max_drawdown = _row_max_drawdown_returns(returns_row, explicit_baseline)
    else:
        max_drawdown = _row_max_drawdown(prices_row, explicit_baseline)
    if returns_kind:
        wealth = return_wealth
        periods = count
        first_price = np.nan
    else:
        price_count, first, last, first_price, last_price = _price_endpoints(prices_row)
        wealth = last_price / first_price
        periods = price_count - 1
    return (
        count,
        mean,
        std,
        excess_mean,
        excess_std,
        downside,
        best,
        worst,
        win_rate,
        profit_factor,
        skew,
        kurtosis,
        max_drawdown,
        wealth,
        periods,
        first,
        last,
        first_price,
    )


@njit(cache=True)
def batch_row_stats(
    returns: Array,
    prices: Array,
    rate: float,
    returns_kind: bool,
    explicit_baseline: bool,
) -> tuple:
    """Return per-row batch statistics in one fused pass over the matrices."""
    rows = returns.shape[0]
    count_out = np.empty(rows, np.int64)
    mean = np.empty(rows)
    std = np.empty(rows)
    excess_mean = np.empty(rows)
    excess_std = np.empty(rows)
    downside = np.empty(rows)
    best = np.empty(rows)
    worst = np.empty(rows)
    win_rate = np.empty(rows)
    profit_factor = np.empty(rows)
    skew = np.empty(rows)
    kurtosis = np.empty(rows)
    max_drawdown = np.empty(rows)
    wealth = np.empty(rows)
    periods = np.empty(rows)
    first_index = np.empty(rows, np.int64)
    last_index = np.empty(rows, np.int64)
    first_price = np.empty(rows)
    for row in range(rows):
        (
            count_out[row],
            mean[row],
            std[row],
            excess_mean[row],
            excess_std[row],
            downside[row],
            best[row],
            worst[row],
            win_rate[row],
            profit_factor[row],
            skew[row],
            kurtosis[row],
            max_drawdown[row],
            wealth[row],
            periods[row],
            first_index[row],
            last_index[row],
            first_price[row],
        ) = _batch_row(returns[row], prices[row], rate, returns_kind, explicit_baseline)
    return (
        count_out,
        mean,
        std,
        excess_mean,
        excess_std,
        downside,
        best,
        worst,
        win_rate,
        profit_factor,
        skew,
        kurtosis,
        max_drawdown,
        wealth,
        periods,
        first_index,
        last_index,
        first_price,
    )
