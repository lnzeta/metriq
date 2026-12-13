"""Row-wise batch metrics over a 2D price or return matrix.

The batch entry point returns a struct of arrays and never builds a pandas
object.  Metrics are computed with the same formulas as the scalar helpers, so
each row matches a single-series call up to floating-point summation order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from metriq.core.drawdown import BaselinePolicy, max_drawdown_rows
from metriq.core.types import (
    DateArray,
    FloatArray,
    IntArray,
    Kind,
    as_datetime64_ns,
    as_float64_2d,
    as_kind,
    as_scalar_float,
)

type CagrBasis = str

_DEFAULT_ANNUALIZATION = 252.0
_FPERR_TOLERANCE = 1e-14
_MIN_OBSERVATIONS = 2
# Elements (rows * observations) above which the fused kernel wins on a
# first (cold) call; that call pays the numba import and disk-cache load
# (~0.6 s measured), so the threshold sits near the measured break-even
# against the numpy path.  Once compiled, dispatch drops to the lower
# compiled threshold above which the kernel already wins warm.
_NUMBA_MIN_WORK = 4_000_000
_NUMBA_COMPILED_MIN_WORK = 1_000_000
_NUMBA_STATE: dict[str, Any] = {}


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


@dataclass(frozen=True, slots=True)
class _RowStats:
    """Intermediate per-row statistics before annualized assembly."""

    count: IntArray | FloatArray
    mean: FloatArray
    std: FloatArray
    excess_mean: FloatArray
    excess_std: FloatArray
    downside: FloatArray
    best: FloatArray
    worst: FloatArray
    win_rate: FloatArray
    profit_factor: FloatArray
    skew: FloatArray
    kurtosis: FloatArray
    max_drawdown: FloatArray
    wealth: FloatArray
    periods: FloatArray
    first: IntArray
    last: IntArray
    first_price: FloatArray


def _row_count(mask: np.ndarray) -> FloatArray:
    """Return a float count per row."""
    return np.count_nonzero(mask, axis=1).astype(np.float64)


def _row_mean(values: FloatArray, mask: np.ndarray, count: FloatArray | None = None) -> FloatArray:
    """Return a NaN-aware row mean without empty-slice warnings."""
    if count is None:
        count = _row_count(mask)
    total = np.where(mask, values, 0.0).sum(axis=1)
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    np.divide(total, count, out=result, where=count > 0)
    return result


def _row_std(values: FloatArray, mask: np.ndarray | None = None) -> FloatArray:
    """Return a NaN-aware sample standard deviation (ddof=1) per row."""
    count = _row_count(~np.isnan(values) if mask is None else mask)
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    enough = count >= _MIN_OBSERVATIONS
    if bool(enough.any()):
        subset = values if bool(enough.all()) else values[enough]
        result[enough] = np.nanstd(subset, axis=1, ddof=1)
    return result


def _row_endpoints(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return first and last true indices per row."""
    first = np.argmax(mask, axis=1)
    last = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    return first, last


def _zero_out_fperr(values: FloatArray) -> FloatArray:
    """Apply pandas' tiny-moment threshold."""
    return np.where(np.abs(values) < _FPERR_TOLERANCE, 0.0, values)


def _row_shape(
    values: FloatArray, mask: np.ndarray, count: FloatArray, mean: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return pandas-compatible row skewness and excess kurtosis.

    Both moments share one deviations matrix and the caller's count/mean,
    instead of rebuilding them per statistic.
    """
    deviations = values - mean[:, None]
    deviations[~mask] = 0.0
    second = _zero_out_fperr(np.einsum("ij,ij->i", deviations, deviations))
    third = _zero_out_fperr(np.einsum("ij,ij,ij->i", deviations, deviations, deviations))
    fourth = _zero_out_fperr(
        np.einsum("ij,ij,ij,ij->i", deviations, deviations, deviations, deviations)
    )
    skew = np.full(values.shape[0], np.nan, dtype=np.float64)
    valid_skew = count >= 3  # noqa: PLR2004
    coefficient = np.zeros_like(count)
    coefficient[valid_skew] = (
        count[valid_skew] * np.sqrt(count[valid_skew] - 1.0) / (count[valid_skew] - 2.0)
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        skew_candidate = coefficient * third / second**1.5
    skew[valid_skew] = skew_candidate[valid_skew]
    skew[valid_skew & (second == 0)] = np.nan

    kurtosis = np.full(values.shape[0], np.nan, dtype=np.float64)
    valid_kurtosis = count >= 4  # noqa: PLR2004
    numerator = count * (count + 1.0) * (count - 1.0) * fourth
    denominator = (count - 2.0) * (count - 3.0) * second**2
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        adjustment = 3.0 * (count - 1.0) ** 2 / ((count - 2.0) * (count - 3.0))
        kurtosis_candidate = numerator / denominator - adjustment
    kurtosis[valid_kurtosis] = kurtosis_candidate[valid_kurtosis]
    kurtosis[valid_kurtosis & (second == 0)] = np.nan
    return skew, kurtosis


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
    annualization = as_scalar_float(annualization, name="annualization")
    rf = as_scalar_float(rf, name="rf")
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
        prices_matrix: FloatArray | None = array
    else:
        returns_matrix = array
        prices_matrix = None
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
    prices: FloatArray | None,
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
    rate = 0.0 if rf == 0 else (1.0 + rf) ** (1.0 / annualization) - 1.0
    stats = _row_stats(returns, prices, kind, drawdown_baseline, rate)
    return _assemble(
        stats,
        dates,
        kind=kind,
        annualization=annualization,
        annualize=annualize,
        cagr_basis=cagr_basis,
    )


def _assemble(
    stats: _RowStats,
    dates: DateArray,
    *,
    kind: Kind,
    annualization: float,
    annualize: bool,
    cagr_basis: CagrBasis,
) -> dict[str, FloatArray]:
    """Assemble batch metrics from per-row statistics."""
    mean = stats.mean * annualization if annualize else stats.mean
    volatility = stats.std * np.sqrt(annualization) if annualize else stats.std
    with np.errstate(invalid="ignore", divide="ignore"):
        sharpe = stats.excess_mean / stats.excess_std
        sortino = stats.excess_mean / stats.downside
        sharpe[stats.count < _MIN_OBSERVATIONS] = np.nan
        sharpe[stats.excess_std == 0] = np.nan
        sortino[stats.count < 1] = np.nan
        sortino[stats.downside == 0] = np.nan
    if annualize:
        sharpe = sharpe * np.sqrt(annualization)
        sortino = sortino * np.sqrt(annualization)
    total, growth_rate = _growth_rates(
        stats,
        dates,
        kind=kind,
        annualization=annualization,
        cagr_basis=cagr_basis,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        calmar = growth_rate / np.abs(stats.max_drawdown)
    return {
        "total_return": total,
        "cagr": growth_rate,
        "mean": mean,
        "volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": stats.max_drawdown,
        "calmar": calmar,
        "best": stats.best,
        "worst": stats.worst,
        "win_rate": stats.win_rate,
        "profit_factor": stats.profit_factor,
        "skew": stats.skew,
        "kurtosis": stats.kurtosis,
    }


def _growth_rates(
    stats: _RowStats,
    dates: DateArray,
    *,
    kind: Kind,
    annualization: float,
    cagr_basis: CagrBasis,
) -> tuple[FloatArray, FloatArray]:
    """Return total return and CAGR from per-row growth statistics."""
    wealth = stats.wealth
    periods = stats.periods
    if kind == "prices":
        total = np.where((periods >= 1.0) & (stats.first_price > 0.0), wealth - 1.0, np.nan)
    else:
        total = np.where(periods > 0.0, wealth - 1.0, np.nan)
    if cagr_basis == "calendar":
        seconds = (dates[stats.last] - dates[stats.first]) / np.timedelta64(1, "s")
        years = seconds.astype(np.float64) / (365.25 * 86_400.0)
    else:
        years = periods / annualization
    growth_rate = np.full(wealth.shape[0], np.nan, dtype=np.float64)
    usable = (years > 0) & np.isfinite(wealth) & (wealth >= 0) & (periods > 0)
    if kind == "prices":
        usable = usable & (stats.first_price > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        growth_rate[usable] = wealth[usable] ** (1.0 / years[usable]) - 1.0
    return total, growth_rate


def _numba_backend() -> Any:
    """Return the optional numba backend, importing it at most once."""
    if "backend" not in _NUMBA_STATE:
        try:
            from metriq.optional import numba as backend  # noqa: PLC0415
        except ImportError:
            backend = None
        _NUMBA_STATE["backend"] = backend
    return _NUMBA_STATE["backend"]


def _row_stats(
    returns: FloatArray,
    prices: FloatArray | None,
    kind: Kind,
    drawdown_baseline: BaselinePolicy,
    rate: float,
) -> _RowStats:
    """Return per-row statistics from the fused kernel when it is eligible."""
    compiled: set[str] = _NUMBA_STATE.setdefault("compiled", set())
    threshold = _NUMBA_COMPILED_MIN_WORK if "batch_row_stats" in compiled else _NUMBA_MIN_WORK
    backend = _numba_backend() if returns.size >= threshold else None
    if backend is None:
        resolved = _prices_matrix(returns) if prices is None else prices
        return _row_stats_numpy(returns, resolved, kind, drawdown_baseline, rate)
    stats = _row_stats_numba(
        backend,
        returns,
        returns if prices is None else prices,
        kind=kind,
        drawdown_baseline=drawdown_baseline,
        rate=rate,
    )
    compiled.add("batch_row_stats")
    return stats


def _prices_matrix(returns: FloatArray) -> FloatArray:
    """Return unit-baseline prices compounded from a return matrix."""
    return np.cumprod(np.where(np.isnan(returns), 1.0, 1.0 + returns), axis=1)


def _row_stats_numpy(
    returns: FloatArray,
    prices: FloatArray,
    kind: Kind,
    drawdown_baseline: BaselinePolicy,
    rate: float,
) -> _RowStats:
    """Compute per-row statistics with numpy passes."""
    valid = ~np.isnan(returns)
    count = _row_count(valid)
    mean = _row_mean(returns, valid, count)
    excess = returns - rate
    excess_mean = _row_mean(excess, valid, count)
    skew, kurtosis = _row_shape(returns, valid, count, mean)
    if kind == "prices":
        price_valid = ~np.isnan(prices)
        periods = _row_count(price_valid) - 1.0
        first, last = _row_endpoints(price_valid)
        rows = np.arange(prices.shape[0])
        first_price = prices[rows, first]
        with np.errstate(invalid="ignore", divide="ignore"):
            wealth = prices[rows, last] / first_price
    else:
        periods = count
        first, last = _row_endpoints(valid)
        first_price = np.full(returns.shape[0], np.nan)
        wealth = np.prod(np.where(valid, 1.0 + returns, 1.0), axis=1)
    return _RowStats(
        count=count,
        mean=mean,
        std=_row_std(returns, valid),
        excess_mean=excess_mean,
        excess_std=_row_std(excess, valid),
        downside=np.sqrt(_row_mean(np.minimum(excess, 0.0) ** 2, valid, count)),
        best=_row_extreme(returns, valid, maximum=True, count=count),
        worst=_row_extreme(returns, valid, maximum=False, count=count),
        win_rate=_row_win_rate(returns, valid, count),
        profit_factor=_row_profit_factor(returns),
        skew=skew,
        kurtosis=kurtosis,
        max_drawdown=max_drawdown_rows(
            prices,
            baseline=drawdown_baseline,
            from_returns=kind == "returns",
        ),
        wealth=wealth,
        periods=periods,
        first=first,
        last=last,
        first_price=first_price,
    )


def _row_stats_numba(
    backend: Any,
    returns: FloatArray,
    prices: FloatArray,
    *,
    kind: Kind,
    drawdown_baseline: BaselinePolicy,
    rate: float,
) -> _RowStats:
    """Compute per-row statistics with the fused optional kernel.

    For return input the kernel derives wealth from the returns, so the
    ``prices`` argument is an unused same-shaped placeholder; a reconstructed
    price matrix is never allocated on this path.
    """
    (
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
    ) = backend.batch_row_stats(
        returns,
        prices,
        rate,
        kind == "returns",
        drawdown_baseline == "explicit",
    )
    return _RowStats(
        count=count,
        mean=mean,
        std=std,
        excess_mean=excess_mean,
        excess_std=excess_std,
        downside=downside,
        best=best,
        worst=worst,
        win_rate=win_rate,
        profit_factor=profit_factor,
        skew=skew,
        kurtosis=kurtosis,
        max_drawdown=max_drawdown,
        wealth=wealth,
        periods=periods,
        first=first,
        last=last,
        first_price=first_price,
    )


def _row_extreme(
    values: FloatArray,
    mask: np.ndarray,
    *,
    maximum: bool,
    count: FloatArray | None = None,
) -> FloatArray:
    """Return the row maximum or minimum of observed values."""
    if count is None:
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
