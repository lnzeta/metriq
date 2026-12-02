"""Row-wise batch metrics over a 2D price or return matrix.

The batch entry point returns a struct of arrays and never builds a pandas
object.  Metrics are computed with the same formulas as the scalar helpers, so
each row matches a single-series call up to floating-point summation order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metriq.core.drawdown import BaselinePolicy, drawdown_series
from metriq.core.types import (
    DateArray,
    FloatArray,
    Kind,
    as_datetime64_ns,
    as_float64_2d,
    as_kind,
)

type CagrBasis = str

_DEFAULT_ANNUALIZATION = 252.0
_FPERR_TOLERANCE = 1e-14
_MIN_OBSERVATIONS = 2


@dataclass(frozen=True, slots=True, eq=False)
class BatchMetrics:
    """Struct-of-arrays batch metrics, one entry per input row."""

    total_return: FloatArray
    cagr: FloatArray
    mean: FloatArray
    volatility: FloatArray
    sharpe: FloatArray
    sortino: FloatArray
    max_drawdown: FloatArray
    calmar: FloatArray
    best: FloatArray
    worst: FloatArray
    win_rate: FloatArray
    profit_factor: FloatArray
    skew: FloatArray
    kurtosis: FloatArray
    annualization: float
    kind: Kind


def _row_count(mask: np.ndarray) -> FloatArray:
    """Return a float count per row."""
    return np.count_nonzero(mask, axis=1).astype(np.float64)


def _row_mean(values: FloatArray, mask: np.ndarray) -> FloatArray:
    """Return a NaN-aware row mean without empty-slice warnings."""
    count = _row_count(mask)
    total = np.where(mask, values, 0.0).sum(axis=1)
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    np.divide(total, count, out=result, where=count > 0)
    return result


def _row_std(values: FloatArray) -> FloatArray:
    """Return a NaN-aware sample standard deviation (ddof=1) per row."""
    count = _row_count(~np.isnan(values))
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    enough = count >= _MIN_OBSERVATIONS
    if bool(enough.any()):
        result[enough] = np.nanstd(values[enough], axis=1, ddof=1)
    return result


def _row_endpoints(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return first and last true indices per row."""
    first = np.argmax(mask, axis=1)
    last = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    return first, last


def _zero_out_fperr(values: FloatArray) -> FloatArray:
    """Apply pandas' tiny-moment threshold."""
    return np.where(np.abs(values) < _FPERR_TOLERANCE, 0.0, values)


def _row_skew(values: FloatArray, mask: np.ndarray) -> FloatArray:
    """Return pandas-compatible row skewness."""
    count = _row_count(mask)
    mean = _row_mean(values, mask)
    deviations = np.where(mask, values - mean[:, None], 0.0)
    second = _zero_out_fperr((deviations**2).sum(axis=1))
    third = _zero_out_fperr((deviations**3).sum(axis=1))
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    valid = count >= 3  # noqa: PLR2004
    coefficient = np.zeros_like(count)
    coefficient[valid] = count[valid] * np.sqrt(count[valid] - 1.0) / (count[valid] - 2.0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        candidate = coefficient * third / second**1.5
    result[valid] = candidate[valid]
    result[valid & (second == 0)] = np.nan
    return result


def _row_kurtosis(values: FloatArray, mask: np.ndarray) -> FloatArray:
    """Return pandas-compatible row excess kurtosis."""
    count = _row_count(mask)
    mean = _row_mean(values, mask)
    deviations = np.where(mask, values - mean[:, None], 0.0)
    second = _zero_out_fperr((deviations**2).sum(axis=1))
    fourth = _zero_out_fperr((deviations**4).sum(axis=1))
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    valid = count >= 4  # noqa: PLR2004
    numerator = count * (count + 1.0) * (count - 1.0) * fourth
    denominator = (count - 2.0) * (count - 3.0) * second**2
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        adjustment = 3.0 * (count - 1.0) ** 2 / ((count - 2.0) * (count - 3.0))
        candidate = numerator / denominator - adjustment
    result[valid] = candidate[valid]
    result[valid & (second == 0)] = np.nan
    return result


def batch_metrics(
    navs: object,
    dates: object,
    *,
    kind: Kind = "prices",
    annualization: float = _DEFAULT_ANNUALIZATION,
    rf: float = 0.0,
    annualize: bool = True,
    cagr_basis: CagrBasis = "calendar",
    drawdown_baseline: BaselinePolicy = "running_max",
) -> BatchMetrics:
    """Calculate performance metrics for every row of a matrix.

    Args:
        navs: ``(n_series, n_obs)`` prices or simple returns.
        dates: Shared strictly increasing dates with ``n_obs`` entries.
        kind: ``"prices"`` or ``"returns"``.
        annualization: Periods per year.
        rf: Annualized scalar risk-free rate (batch risk-free series are not
            supported).
        annualize: Annualize mean, volatility, Sharpe, and Sortino.
        cagr_basis: ``"calendar"`` or ``"periods"``.
        drawdown_baseline: ``"running_max"`` or ``"explicit"``.

    Returns:
        A :class:`BatchMetrics` struct of arrays.

    Raises:
        ValueError: If inputs are invalid, ``kind``/``cagr_basis`` is
            unsupported, or annualization is not positive.
    """
    series_kind = as_kind(kind)
    array = as_float64_2d(navs, name="navs")
    dates_array = as_datetime64_ns(dates, n_obs=array.shape[1])
    if cagr_basis not in {"calendar", "periods"}:
        msg = f"cagr_basis must be 'calendar' or 'periods', got {cagr_basis!r}"
        raise ValueError(msg)
    if not np.isfinite(annualization) or annualization <= 0:
        msg = f"annualization must be finite and positive, got {annualization}"
        raise ValueError(msg)
    if not np.isfinite(rf):
        msg = f"rf must be finite, got {rf}"
        raise ValueError(msg)
    if series_kind == "prices":
        returns_matrix = np.full_like(array, np.nan)
        returns_matrix[:, 1:] = array[:, 1:] / array[:, :-1] - 1.0
        prices_matrix = array
    else:
        returns_matrix = array
        prices_matrix = np.cumprod(np.where(np.isnan(array), 1.0, 1.0 + array), axis=1)
    result = _compute(
        returns_matrix,
        prices_matrix,
        dates_array,
        kind=series_kind,
        annualization=annualization,
        rf=rf,
        annualize=annualize,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
    )
    return BatchMetrics(**result, annualization=annualization, kind=series_kind)


def _compute(
    returns: FloatArray,
    prices: FloatArray,
    dates: DateArray,
    *,
    kind: Kind,
    annualization: float,
    rf: float,
    annualize: bool,
    cagr_basis: CagrBasis,
    drawdown_baseline: BaselinePolicy,
) -> dict[str, FloatArray]:
    """Compute every batch metric from aligned matrices."""
    valid = ~np.isnan(returns)
    count = _row_count(valid)
    mean = _row_mean(returns, valid)
    standard_deviation = _row_std(returns)
    mean_out = mean * annualization if annualize else mean
    volatility = standard_deviation * np.sqrt(annualization) if annualize else standard_deviation
    rate = 0.0 if rf == 0 else (1.0 + rf) ** (1.0 / annualization) - 1.0
    excess = returns - rate
    excess_mean = _row_mean(excess, valid)
    excess_std = _row_std(excess)
    downside = np.sqrt(_row_mean(np.minimum(excess, 0.0) ** 2, valid))
    with np.errstate(invalid="ignore", divide="ignore"):
        sharpe = excess_mean / excess_std
        sortino = excess_mean / downside
        sharpe[count < _MIN_OBSERVATIONS] = np.nan
        sharpe[excess_std == 0] = np.nan
        sortino[count < 1] = np.nan
        sortino[downside == 0] = np.nan
    if annualize:
        sharpe = sharpe * np.sqrt(annualization)
        sortino = sortino * np.sqrt(annualization)
    total, growth_rate = _batch_growth(
        returns,
        prices,
        dates,
        kind=kind,
        annualization=annualization,
        cagr_basis=cagr_basis,
    )
    maximum_drawdown = np.empty(returns.shape[0], dtype=np.float64)
    for row in range(prices.shape[0]):
        series = drawdown_series(
            prices[row],
            baseline=drawdown_baseline,
            from_returns=kind == "returns",
        )
        observed = series[~np.isnan(series)]
        maximum_drawdown[row] = float(observed.min()) if observed.size else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        calmar = growth_rate / np.abs(maximum_drawdown)
    return {
        "total_return": total,
        "cagr": growth_rate,
        "mean": mean_out,
        "volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": maximum_drawdown,
        "calmar": calmar,
        "best": _row_extreme(returns, valid, maximum=True),
        "worst": _row_extreme(returns, valid, maximum=False),
        "win_rate": _row_win_rate(returns, valid, count),
        "profit_factor": _row_profit_factor(returns),
        "skew": _row_skew(returns, valid),
        "kurtosis": _row_kurtosis(returns, valid),
    }


def _row_extreme(values: FloatArray, mask: np.ndarray, *, maximum: bool) -> FloatArray:
    """Return the row maximum or minimum of observed values."""
    count = _row_count(mask)
    if maximum:
        filled = np.where(mask, values, -np.inf)
        result = filled.max(axis=1)
    else:
        filled = np.where(mask, values, np.inf)
        result = filled.min(axis=1)
    result = result.astype(np.float64)
    result[count == 0] = np.nan
    return result


def _row_win_rate(values: FloatArray, mask: np.ndarray, count: FloatArray) -> FloatArray:
    """Return row-wise win rates."""
    wins = np.count_nonzero(values > 0, axis=1).astype(np.float64)
    non_zero = np.count_nonzero(mask & (values != 0), axis=1).astype(np.float64)
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    np.divide(wins, non_zero, out=result, where=non_zero > 0)
    result[count == 0] = np.nan
    result[(count > 0) & (non_zero == 0)] = 0.0
    return result


def _row_profit_factor(values: FloatArray) -> FloatArray:
    """Return row-wise profit factors."""
    wins = np.where(values >= 0, values, 0.0)
    wins = np.nansum(wins, axis=1)
    losses = np.nansum(np.where(values < 0, -values, 0.0), axis=1)
    result = np.full(values.shape[0], np.inf, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result[losses > 0] = wins[losses > 0] / losses[losses > 0]
    result[(losses == 0) & (wins == 0)] = 0.0
    return result


def _batch_growth(
    returns: FloatArray,
    prices: FloatArray,
    dates: DateArray,
    *,
    kind: Kind,
    annualization: float,
    cagr_basis: CagrBasis,
) -> tuple[FloatArray, FloatArray]:
    """Return total return and CAGR for every row."""
    if kind == "prices":
        price_valid = ~np.isnan(prices)
        price_count = _row_count(price_valid)
        first, last = _row_endpoints(price_valid)
        rows = np.arange(prices.shape[0])
        first_price = prices[rows, first]
        last_price = prices[rows, last]
        with np.errstate(invalid="ignore", divide="ignore"):
            wealth = last_price / first_price
        total = wealth - 1.0
        total[(price_count < _MIN_OBSERVATIONS) | (first_price <= 0)] = np.nan
        periods = price_count - 1.0
        first_date, last_date = first, last
    else:
        valid = ~np.isnan(returns)
        count = _row_count(valid)
        wealth = np.prod(np.where(valid, 1.0 + returns, 1.0), axis=1)
        total = np.full(returns.shape[0], np.nan, dtype=np.float64)
        total[count > 0] = wealth[count > 0] - 1.0
        periods = count
        first_date, last_date = _row_endpoints(valid)
    if cagr_basis == "calendar":
        seconds = (dates[last_date] - dates[first_date]) / np.timedelta64(1, "s")
        years = seconds.astype(np.float64) / (365.25 * 86_400.0)
    else:
        years = periods / annualization
    growth_rate = np.full(returns.shape[0], np.nan, dtype=np.float64)
    usable = (years > 0) & np.isfinite(wealth) & (wealth >= 0) & (periods > 0)
    if kind == "prices":
        usable = usable & (first_price > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        growth_rate[usable] = wealth[usable] ** (1.0 / years[usable]) - 1.0
    return total, growth_rate
