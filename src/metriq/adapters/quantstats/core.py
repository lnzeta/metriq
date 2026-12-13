"""quantstats 0.0.86-compatible numeric functions and metrics tables.

The module maps pandas inputs to :mod:`metriq.core`, then assembles the
compatibility containers. No performance formula, return conversion,
resampling loop, cache, or drawdown-episode search lives here; the core engine
owns all numeric work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from metriq.core import dates as core_dates
from metriq.core import drawdown as core_drawdown
from metriq.core import metrics as core_metrics
from metriq.core import periods as core_periods
from metriq.core import returns as core_returns

if TYPE_CHECKING:
    from collections.abc import Callable

    from metriq.core.types import DateArray, FloatArray

type Aggregate = str | None

_DETAIL_COLUMNS = (
    "start",
    "valley",
    "end",
    "days",
    "max drawdown",
    "99% max drawdown",
)
_BASIC_ROWS = (
    "Start Period",
    "End Period",
    "Risk-Free Rate",
    "Time in Market",
    "Cumulative Return",
    "CAGR﹪",
    "Sharpe",
    "Prob. Sharpe Ratio",
    "Sortino",
    "Sortino/√2",
    "Omega",
    "Max Drawdown",
    "Max DD Date",
    "Max DD Period Start",
    "Max DD Period End",
    "Longest DD Days",
    "Gain/Pain Ratio",
    "Gain/Pain (1M)",
    "Payoff Ratio",
    "Profit Factor",
    "Common Sense Ratio",
    "CPC Index",
    "Tail Ratio",
    "Outlier Win Ratio",
    "Outlier Loss Ratio",
    "MTD",
    "3M",
    "6M",
    "YTD",
    "1Y",
    "3Y (ann.)",
    "5Y (ann.)",
    "10Y (ann.)",
    "All-time (ann.)",
    "Avg. Drawdown",
    "Avg. Drawdown Days",
    "Recovery Factor",
    "Ulcer Index",
    "Serenity Index",
)
_FULL_ROWS = (
    "Start Period",
    "End Period",
    "Risk-Free Rate",
    "Time in Market",
    "Cumulative Return",
    "CAGR﹪",
    "Sharpe",
    "Prob. Sharpe Ratio",
    "Smart Sharpe",
    "Sortino",
    "Smart Sortino",
    "Sortino/√2",
    "Smart Sortino/√2",
    "Omega",
    "Max Drawdown",
    "Max DD Date",
    "Max DD Period Start",
    "Max DD Period End",
    "Longest DD Days",
    "Volatility (ann.)",
    "R^2",
    "Information Ratio",
    "Calmar",
    "Skew",
    "Kurtosis",
    "Ulcer Performance Index",
    "Risk-Adjusted Return",
    "Risk-Return Ratio",
    "Avg. Return",
    "Avg. Win",
    "Avg. Loss",
    "Win/Loss Ratio",
    "Profit Ratio",
    "Expected Daily",
    "Expected Monthly",
    "Expected Yearly",
    "Kelly Criterion",
    "Risk of Ruin",
    "Daily Value-at-Risk",
    "Expected Shortfall (cVaR)",
    "Max Consecutive Wins",
    "Max Consecutive Losses",
    "Gain/Pain Ratio",
    "Gain/Pain (1M)",
    "Payoff Ratio",
    "Profit Factor",
    "Common Sense Ratio",
    "CPC Index",
    "Tail Ratio",
    "Outlier Win Ratio",
    "Outlier Loss Ratio",
    "MTD",
    "3M",
    "6M",
    "YTD",
    "1Y",
    "3Y (ann.)",
    "5Y (ann.)",
    "10Y (ann.)",
    "All-time (ann.)",
    "Best Day",
    "Worst Day",
    "Best Month",
    "Worst Month",
    "Best Year",
    "Worst Year",
    "Avg. Drawdown",
    "Avg. Drawdown Days",
    "Recovery Factor",
    "Ulcer Index",
    "Serenity Index",
    "Avg. Up Month",
    "Avg. Down Month",
    "Win Days",
    "Win Month",
    "Win Quarter",
    "Win Year",
    "Beta",
    "Alpha",
    "Correlation",
    "Treynor Ratio",
)
_BENCHMARK_ROWS = ("R^2", "Information Ratio", "Beta", "Alpha", "Correlation", "Treynor Ratio")
_EMPTY_DRAWDOWN_ROWS = ("Avg. Drawdown Days",)


def _frame_or_series(data: object) -> pd.Series | pd.DataFrame:
    """Require pandas input."""
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        msg = f"Input data must be pandas Series or DataFrame, got {type(data).__name__}"
        raise TypeError(msg)
    if data.dropna().empty:
        msg = "Input data contains only NaN values" if len(data) else "Input data cannot be empty"
        raise ValueError(msg)
    return data


def _mapped(
    data: pd.Series | pd.DataFrame,
    function: Callable[[pd.Series], float],
) -> float | pd.Series:
    """Apply a scalar function to a Series or to every DataFrame column."""
    if isinstance(data, pd.Series):
        return function(data)
    return pd.Series({column: function(data[column]) for column in data.columns})


def _values(series: pd.Series) -> FloatArray:
    """Return a float array with missing values as NaN."""
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def _naive_index(series: pd.Series) -> pd.DatetimeIndex:
    """Return a timezone-naive DatetimeIndex."""
    index = series.index
    if not isinstance(index, pd.DatetimeIndex):
        msg = f"input must have a DatetimeIndex, got {type(index).__name__}"
        raise TypeError(msg)
    if index.tz is not None:
        index = index.tz_localize(None)
    return index


def _dates(series: pd.Series) -> DateArray:
    """Return the series dates as ``datetime64[ns]``."""
    return _naive_index(series).to_numpy(dtype="datetime64[ns]")


def _rf_scalar(rf: object) -> float:
    """Reduce a scalar or rate series to the report's single risk-free rate."""
    if isinstance(rf, pd.DataFrame):
        flattened = rf.to_numpy(dtype=float).ravel()
        value = core_metrics.mean_return(flattened, annualize=False)
    elif isinstance(rf, pd.Series):
        value = core_metrics.mean_return(rf.to_numpy(dtype=float), annualize=False)
    else:
        return float(cast("float", rf))
    return value if pd.notna(value) else 0.0


def _rate(rf: object, index: pd.DatetimeIndex, annualization: float) -> float | FloatArray:
    """Align a rate series onto an index; scalars pass through.

    A scalar rate is deannualized by the core metric helpers.  An aligned rate
    series is deannualized here because the core excess-return helper treats an
    array rate as an already-per-period series.
    """
    if isinstance(rf, pd.DataFrame):
        rf = rf.iloc[:, 0]
    if isinstance(rf, pd.Series):
        aligned = rf.reindex(index).ffill().bfill().fillna(0.0)
        return core_returns.deannualize_rates(aligned.to_numpy(dtype=np.float64), annualization)
    return float(cast("float", rf))


def _aggregate_values(
    values: FloatArray,
    dates: DateArray,
    aggregate: str,
    *,
    compounded: bool,
) -> FloatArray:
    """Aggregate returns by a period string."""
    result = values
    key = str(aggregate)
    lower = key.lower()
    if key.lower() in {"w", "eow"} or "week" in lower:
        grouped = core_periods.grouped_returns(values, dates, "week", compounded=compounded)
        result = grouped.values  # noqa: PD011
    elif key == "ME" or "eom" in lower:
        grouped = core_periods.grouped_returns(values, dates, "month", compounded=compounded)
        result = grouped.values  # noqa: PD011
    elif key == "QE" or "eoq" in lower:
        grouped = core_periods.grouped_returns(values, dates, "quarter", compounded=compounded)
        result = grouped.values  # noqa: PD011
    elif key == "YE" or any(token in lower for token in ("year", "eoy", "yoy")):
        result = core_periods.component_returns(
            values, dates, component="year", compounded=compounded
        )
    elif "month" in lower:
        result = core_periods.component_returns(
            values, dates, component="month", compounded=compounded
        )
    elif "quarter" in lower:
        result = core_periods.component_returns(
            values, dates, component="quarter", compounded=compounded
        )
    return result


def cagr(
    returns: pd.Series | pd.DataFrame,
    rf: float = 0.0,  # noqa: ARG001
    compounded: bool = True,
    periods: int = 252,
) -> float | pd.Series:
    """Calculate the compound annual growth rate.

    Args:
        returns: Simple returns.
        rf: Accepted for compatibility; not subtracted.
        compounded: Compound returns; otherwise sum them.
        periods: Periods per year.

    Returns:
        The CAGR, or a Series of them for DataFrame input.
    """
    data = _frame_or_series(returns)

    def calculate(series: pd.Series) -> float:
        prepared = core_returns.prepare_returns(_values(series), apply_rf=False)
        observed = prepared[~np.isnan(prepared)]
        total = (
            core_returns.comp(observed, nan_policy="zero")
            if compounded
            else core_metrics.total_return(observed, kind="returns", compounded=False)
        )
        return core_metrics.cagr_from_total(total, int(series.count()), float(periods))

    return _mapped(data, calculate)


def volatility(
    returns: pd.Series | pd.DataFrame,
    periods: int = 252,
    annualize: bool = True,
    prepare_returns: bool = True,
) -> float | pd.Series:
    """Calculate the standard deviation of returns.

    Args:
        returns: Simple returns.
        periods: Periods per year.
        annualize: Scale by ``sqrt(periods)``.
        prepare_returns: Convert price-like input to returns first.

    Returns:
        The volatility, or a Series of them for DataFrame input.
    """
    data = _frame_or_series(returns)

    def calculate(series: pd.Series) -> float:
        values = _values(series)
        if prepare_returns:
            values = core_returns.prepare_returns(values)
        return core_metrics.volatility(values, annualization=periods, annualize=annualize)

    return _mapped(data, calculate)


def sharpe(
    returns: pd.Series | pd.DataFrame,
    rf: float = 0.0,
    periods: int = 252,
    annualize: bool = True,
    smart: bool = False,
) -> float | pd.Series:
    """Calculate the Sharpe ratio.

    Args:
        returns: Simple returns.
        rf: Annualized scalar risk-free rate or aligned per-period series.
        periods: Periods per year.
        annualize: Annualize the ratio.
        smart: Apply the autocorrelation penalty.

    Returns:
        The Sharpe ratio, or a Series of them for DataFrame input.
    """
    data = _frame_or_series(returns)

    def calculate(series: pd.Series) -> float:
        values = core_returns.prepare_returns(_values(series))
        rate = _rate(rf, _naive_index(series), float(periods))
        return core_metrics.sharpe(
            values,
            rate,
            annualization=periods,
            annualize=annualize,
            zero_risk="inf",
            smart=smart,
        )

    return _mapped(data, calculate)


def sortino(
    returns: pd.Series | pd.DataFrame,
    rf: float = 0.0,
    periods: int = 252,
    annualize: bool = True,
    smart: bool = False,
) -> float | pd.Series:
    """Calculate the Sortino ratio.

    Args:
        returns: Simple returns.
        rf: Annualized scalar risk-free rate or aligned per-period series.
        periods: Periods per year.
        annualize: Annualize the ratio.
        smart: Apply the autocorrelation penalty.

    Returns:
        The Sortino ratio, or a Series of them for DataFrame input.
    """
    data = _frame_or_series(returns)

    def calculate(series: pd.Series) -> float:
        values = core_returns.prepare_returns(_values(series))
        rate = _rate(rf, _naive_index(series), float(periods))
        return core_metrics.sortino(
            values,
            rate,
            annualization=periods,
            annualize=annualize,
            smart=smart,
        )

    return _mapped(data, calculate)


def calmar(
    returns: pd.Series | pd.DataFrame,
    prepare_returns: bool = True,
    compounded: bool = True,
    periods: int = 252,
) -> float | pd.Series:
    """Calculate the Calmar ratio (CAGR over absolute maximum drawdown).

    Args:
        returns: Simple returns.
        prepare_returns: Convert price-like input to returns first.
        compounded: Compound returns for the CAGR numerator.
        periods: Periods per year.

    Returns:
        The Calmar ratio, or a Series of them for DataFrame input.
    """
    data = _frame_or_series(returns)

    def calculate(series: pd.Series) -> float:
        values = (
            core_returns.prepare_returns(_values(series))
            if prepare_returns
            else core_returns.as_lenient_values(_values(series))
        )
        return core_metrics.calmar(
            values,
            kind="returns",
            cagr_basis="periods",
            annualization=periods,
            drawdown_baseline="explicit",
            compounded=compounded,
        )

    return _mapped(data, calculate)


def max_drawdown(prices: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Calculate the maximum drawdown.

    Args:
        prices: Price levels or simple returns, detected automatically.

    Returns:
        The maximum drawdown as a negative fraction, or a Series for DataFrame
        input.
    """
    data = _frame_or_series(prices)
    return _mapped(data, lambda series: core_drawdown.auto_max_drawdown(_values(series)))


def var(
    returns: pd.Series | pd.DataFrame,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
) -> float | pd.Series | np.ndarray:
    """Calculate parametric normal Value at Risk.

    Args:
        returns: Simple returns.
        sigma: Volatility multiplier.
        confidence: Confidence level in ``(0, 1)`` or ``(0, 100)``.
        prepare_returns: Convert price-like input to returns first.

    Returns:
        The Value at Risk, or a Series of them for DataFrame input.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        msg = f"Input data must be pandas Series or DataFrame, got {type(returns).__name__}"
        raise TypeError(msg)

    def calculate(series: pd.Series) -> float:
        values = _values(series)
        if prepare_returns:
            values = core_returns.prepare_returns(values)
        return core_metrics.value_at_risk(
            values, sigma=sigma, confidence=confidence, zero_scale="nan"
        )

    if isinstance(returns, pd.DataFrame):
        # The upstream scipy call broadcasts vector loc/scale into an ndarray.
        return np.array([calculate(returns[column]) for column in returns.columns])
    return calculate(returns)


def win_rate(
    returns: pd.Series | pd.DataFrame,
    aggregate: Aggregate = None,
    compounded: bool = True,
    prepare_returns: bool = True,
) -> float | pd.Series:
    """Calculate the share of winning periods.

    Args:
        returns: Simple returns.
        aggregate: Period string (``"W"``/``"week"``, ``"ME"``, ``"QE"``,
            ``"YE"``, ``"month"``, ``"quarter"``, ``"year"``, or a day
            marker).
        compounded: Compound returns within an aggregate bucket.
        prepare_returns: Convert price-like input to returns first.

    Returns:
        The win rate, or a Series of them for DataFrame input.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        msg = f"Input data must be pandas Series or DataFrame, got {type(returns).__name__}"
        raise TypeError(msg)
    data = returns

    def calculate(series: pd.Series) -> float:
        values = _values(series)
        if prepare_returns:
            values = core_returns.prepare_returns(values)
        if aggregate is not None:
            values = _aggregate_values(values, _dates(series), aggregate, compounded=compounded)
        return core_metrics.win_rate(values, empty="zero")

    return _mapped(data, calculate)


def profit_factor(
    returns: pd.Series | pd.DataFrame,
    prepare_returns: bool = True,
) -> float | pd.Series:
    """Calculate the profit factor (gross wins over gross losses).

    DataFrame input follows the adapter's frame semantics, where a column
    with gains but no losses reports 0.0 while a flat column reports NaN.

    Args:
        returns: Simple returns.
        prepare_returns: Convert price-like input to returns first.

    Returns:
        The profit factor, or a Series of them for DataFrame input.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        msg = f"Input data must be pandas Series or DataFrame, got {type(returns).__name__}"
        raise TypeError(msg)
    policy: core_metrics.ZeroLoss = "zero" if isinstance(returns, pd.DataFrame) else "inf"

    def calculate(series: pd.Series) -> float:
        values = _values(series)
        if prepare_returns:
            values = core_returns.prepare_returns(values)
        return core_metrics.profit_factor(values, zero_loss=policy)

    return _mapped(returns, calculate)


def _details(series: pd.Series) -> pd.DataFrame:
    """Build the drawdown-details frame for one drawdown series."""
    values = _values(series)
    dates = _dates(series)
    episodes = core_drawdown.drawdown_episodes(
        values,
        dates,
        policy="underwater",
        include_clean_depth=True,
        require_transition=True,
    )
    if len(episodes) == 0:
        return pd.DataFrame(
            index=pd.Index([], dtype=object),
            columns=list(_DETAIL_COLUMNS),
        )
    depths = pd.Series(episodes.depth).mul(100.0)
    clean = pd.Series(episodes.clean_depth).mul(100.0)
    return pd.DataFrame(
        {
            "start": pd.DatetimeIndex(episodes.start_dates).strftime("%Y-%m-%d"),
            "valley": pd.DatetimeIndex(episodes.valley_dates).strftime("%Y-%m-%d"),
            "end": pd.DatetimeIndex(episodes.end_dates).strftime("%Y-%m-%d"),
            "days": episodes.length_days.astype(np.int64),
            "max drawdown": depths.to_numpy(),
            "99% max drawdown": clean.to_numpy(),
        }
    )


def drawdown_details(drawdown: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Summarize drawdown episodes.

    Args:
        drawdown: Drawdown series or frame.

    Returns:
        A DataFrame with ``start``, ``valley``, ``end``, ``days``,
        ``max drawdown``, and ``99% max drawdown`` columns.  DataFrame input
        yields per-column frames under a two-level column index.
    """
    if isinstance(drawdown, pd.DataFrame):
        parsed = {column: _details(drawdown[column]) for column in drawdown.columns}
        return pd.concat(parsed, axis=1)
    if not isinstance(drawdown, pd.Series):
        msg = f"Input data must be pandas Series or DataFrame, got {type(drawdown).__name__}"
        raise TypeError(msg)
    return _details(drawdown)


def to_drawdown_series(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Convert returns or prices into a drawdown series.

    Args:
        returns: Simple returns or price levels.

    Returns:
        The drawdown series, or a frame for DataFrame input.
    """
    data = _frame_or_series(returns)

    def calculate(series: pd.Series) -> pd.Series:
        values = core_drawdown.auto_drawdown_series(_values(series))
        index = pd.DatetimeIndex(_naive_index(series).to_numpy())
        return pd.Series(values, index=index, name=series.name)

    if isinstance(data, pd.Series):
        return calculate(data)
    return pd.DataFrame({column: calculate(data[column]) for column in data.columns})


def _drawdown_rows(values: FloatArray, dates: DateArray) -> dict[str, object]:
    """Return the drawdown summary rows for one strategy or benchmark column."""
    drawdown = core_drawdown.auto_drawdown_series(values)
    episodes = core_drawdown.drawdown_episodes(
        drawdown,
        dates,
        policy="underwater",
        require_transition=True,
    )
    summary = core_drawdown.drawdown_summary(episodes)
    if summary is None:
        return {
            "Max Drawdown": "",
            "Max DD Date": "",
            "Max DD Period Start": "",
            "Max DD Period End": "",
            "Longest DD Days": "-",
        }
    return {
        "Max Drawdown": summary.max_drawdown,
        "Max DD Date": pd.Timestamp(summary.valley).strftime("%Y-%m-%d"),
        "Max DD Period Start": pd.Timestamp(summary.start).strftime("%Y-%m-%d"),
        "Max DD Period End": pd.Timestamp(summary.end).strftime("%Y-%m-%d"),
        "Longest DD Days": summary.longest_days,
        "Avg. Drawdown": summary.avg_drawdown,
        "Avg. Drawdown Days": summary.avg_days,
    }


def _lookback_subset(
    column: FloatArray, dates: DateArray, months: int
) -> tuple[FloatArray, DateArray]:
    """Return the upstream quantstats lookback slice (anchor-inclusive).

    Upstream selects ``df[df.index >= today - relativedelta(months=m)]``
    on daily data.  Core ``window_return(months=...)`` instead uses strict
    ``>`` because period-stamped observations dated on the anchor belong
    to the period ending there; the adapter keeps upstream semantics.
    """
    anchor = core_dates.shift_months([dates[-1]], -months)[0]
    mask = dates >= anchor
    return column[mask], dates[mask]


def _lookback_return(
    column: FloatArray, dates: DateArray, months: int, *, compounded: bool
) -> float:
    """Return the upstream trailing lookback return over ``months``."""
    if column.size == 0:
        return 0.0
    subset, _subset_dates = _lookback_subset(column, dates, months)
    if compounded:
        return float(core_returns.comp(subset, nan_policy="zero"))
    return float(np.nansum(subset))


def _lookback_cagr(
    column: FloatArray,
    dates: DateArray,
    months: int,
    *,
    compounded: bool,
    annualization: float,
) -> float:
    """Return the upstream annualized lookback return over ``months``."""
    if column.size == 0:
        return float("nan")
    subset, subset_dates = _lookback_subset(column, dates, months)
    return core_metrics.cagr(
        subset,
        subset_dates,
        kind="returns",
        basis="periods",
        annualization=annualization,
        compounded=compounded,
    )


def _column_metrics(
    values: FloatArray,
    dates: DateArray,
    rf: object,
    *,
    compounded: bool,
    periods_per_year: float,
    full: bool = False,
    smart_penalty: float | None = None,
) -> dict[str, object]:
    """Compute the table rows for one column of filled returns."""
    column = np.array(values, dtype=np.float64, copy=True)
    column[np.isinf(column)] = np.nan
    column[np.isnan(column)] = 0.0
    rate = _rate(rf, pd.DatetimeIndex(dates), periods_per_year)
    total = (
        core_returns.comp(column, nan_policy="zero")
        if compounded
        else core_metrics.total_return(column, kind="returns", compounded=False)
    )
    rows: dict[str, object] = {
        "Time in Market": core_metrics.exposure(column),
        "Cumulative Return": total,
        "CAGR﹪": core_metrics.cagr(
            column,
            kind="returns",
            basis="periods",
            annualization=periods_per_year,
            compounded=compounded,
        ),
        "Sharpe": core_metrics.sharpe(
            column, rate, annualization=periods_per_year, zero_risk="inf"
        ),
        "Prob. Sharpe Ratio": core_metrics.probabilistic_sharpe_ratio(
            column, rate, annualization=periods_per_year
        ),
        "Sortino": core_metrics.sortino(column, rate, annualization=periods_per_year),
        "Sortino/√2": core_metrics.adjusted_sortino(column, rate, annualization=periods_per_year),
        "Omega": core_metrics.omega(column, rate, annualization=periods_per_year),
        "Gain/Pain Ratio": core_metrics.gain_to_pain_ratio(column),
        "Gain/Pain (1M)": core_metrics.gain_to_pain_ratio(column, dates, freq="month"),
        "Payoff Ratio": core_metrics.payoff_ratio(column),
        "Profit Factor": core_metrics.profit_factor(column, zero_loss="zero"),
        "Common Sense Ratio": core_metrics.common_sense_ratio(column, zero_loss="zero"),
        "CPC Index": core_metrics.cpc_index(column, zero_loss="zero"),
        "Tail Ratio": core_metrics.tail_ratio(column),
        "Outlier Win Ratio": core_metrics.outlier_win_ratio(column),
        "Outlier Loss Ratio": core_metrics.outlier_loss_ratio(column),
        "MTD": core_metrics.window_return(column, dates, since="month", compounded=compounded),
        "3M": _lookback_return(column, dates, 3, compounded=compounded),
        "6M": _lookback_return(column, dates, 6, compounded=compounded),
        "YTD": core_metrics.window_return(column, dates, since="year", compounded=compounded),
        "1Y": _lookback_return(column, dates, 12, compounded=compounded),
        "3Y (ann.)": _lookback_cagr(
            column, dates, 35, compounded=compounded, annualization=periods_per_year
        ),
        "5Y (ann.)": _lookback_cagr(
            column, dates, 59, compounded=compounded, annualization=periods_per_year
        ),
        "10Y (ann.)": _lookback_cagr(
            column, dates, 119, compounded=compounded, annualization=periods_per_year
        ),
        "All-time (ann.)": core_metrics.cagr(
            column,
            kind="returns",
            basis="periods",
            annualization=periods_per_year,
            compounded=compounded,
        ),
        "Recovery Factor": core_metrics.recovery_factor(column),
        "Ulcer Index": core_metrics.ulcer_index(column),
        "Serenity Index": (
            np.nan
            if isinstance(rf, (pd.Series, pd.DataFrame))
            else core_metrics.serenity_index(column, _rf_scalar(rf))
        ),
    }
    if full:
        rows.update(
            {
                "Smart Sharpe": core_metrics.sharpe(
                    column,
                    rate,
                    annualization=periods_per_year,
                    zero_risk="inf",
                    smart=True,
                    smart_penalty=smart_penalty,
                ),
                "Smart Sortino": core_metrics.sortino(
                    column,
                    rate,
                    annualization=periods_per_year,
                    smart=True,
                    smart_penalty=smart_penalty,
                ),
                "Smart Sortino/√2": core_metrics.adjusted_sortino(
                    column,
                    rate,
                    annualization=periods_per_year,
                    smart=True,
                    smart_penalty=smart_penalty,
                ),
                "Volatility (ann.)": core_metrics.volatility(
                    column, annualization=periods_per_year
                ),
                "Calmar": core_metrics.calmar(
                    column,
                    kind="returns",
                    cagr_basis="periods",
                    annualization=periods_per_year,
                    drawdown_baseline="explicit",
                    compounded=compounded,
                ),
                "Skew": core_metrics.skew(column),
                "Kurtosis": core_metrics.kurtosis(column),
                "Ulcer Performance Index": (
                    np.nan
                    if isinstance(rf, (pd.Series, pd.DataFrame))
                    else core_metrics.ulcer_performance_index(column, _rf_scalar(rf))
                ),
                "Risk-Adjusted Return": core_metrics.risk_adjusted_return(
                    column, rate, annualization=periods_per_year, compounded=compounded
                ),
                "Risk-Return Ratio": core_metrics.risk_return_ratio(column),
                "Avg. Return": core_metrics.avg_nonzero_return(column),
                "Avg. Win": core_metrics.avg_win_return(column),
                "Avg. Loss": core_metrics.avg_loss_return(column),
                "Win/Loss Ratio": core_metrics.win_loss_ratio(column),
                "Profit Ratio": core_metrics.profit_ratio(column),
                "Expected Daily": core_metrics.expected_return(column, compounded=compounded),
                "Expected Monthly": core_metrics.expected_return(
                    column, dates, freq="month", compounded=compounded
                ),
                "Expected Yearly": core_metrics.expected_return(
                    column, dates, freq="year", compounded=compounded
                ),
                "Kelly Criterion": core_metrics.kelly_criterion(column),
                "Risk of Ruin": core_metrics.risk_of_ruin(column),
                "Daily Value-at-Risk": -abs(core_metrics.value_at_risk(column, zero_scale="nan")),
                "Expected Shortfall (cVaR)": -abs(core_metrics.conditional_value_at_risk(column)),
                "Max Consecutive Wins": float(core_metrics.consecutive_wins(column)),
                "Max Consecutive Losses": float(core_metrics.consecutive_losses(column)),
                "Best Day": core_metrics.best(column, compounded=compounded),
                "Worst Day": core_metrics.worst(column, compounded=compounded),
                "Best Month": core_metrics.best(column, dates, freq="month", compounded=compounded),
                # The report omits ``compounded`` for the worst-month row, so
                # it always compounds within the month.
                "Worst Month": core_metrics.worst(column, dates, freq="month"),
                "Best Year": core_metrics.best(column, dates, freq="year", compounded=compounded),
                "Worst Year": core_metrics.worst(column, dates, freq="year", compounded=compounded),
                "Avg. Up Month": core_metrics.avg_win_return(
                    column, dates, freq="month", compounded=compounded
                ),
                "Avg. Down Month": core_metrics.avg_loss_return(
                    column, dates, freq="month", compounded=compounded
                ),
                "Win Days": core_metrics.win_rate(column, empty="zero"),
                "Win Month": core_metrics.win_rate(
                    column, dates, freq="month", compounded=compounded, empty="zero"
                ),
                "Win Quarter": core_metrics.win_rate(
                    column, dates, freq="quarter", compounded=compounded, empty="zero"
                ),
                "Win Year": core_metrics.win_rate(
                    column, dates, freq="year", compounded=compounded, empty="zero"
                ),
            }
        )
    rows.update(_drawdown_rows(column, dates))
    return rows


def _format_metric(value: object) -> object:
    """Round one table cell and normalize zero, missing, and infinite values."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        number = int(value)
        return 0 if number == 0 else number
    number = float(cast("float", value))
    if not np.isfinite(number):
        return "-"
    rounded = float(np.round(number, 2))
    return 0 if rounded == 0 else rounded


def _format_total(value: object) -> object:
    """Apply the report's source formatting to a cumulative-return cell.

    quantstats formats this row with ``"{:,.2f}"`` before its numeric
    conversion, so a value whose thousands separator makes it unparsable
    survives as a string.
    """
    number = float(cast("float", value))
    text = f"{number:,.2f}"
    try:
        parsed = float(text)
    except ValueError:
        return text
    return _format_metric(parsed)


def _greek_text(value: object) -> str:
    """Format a benchmark-relative Greek the way the report does."""
    number = float(cast("float", value))
    if np.isnan(number):
        return "0.0"
    return str(round(number, 2))


def _percent_text(value: object) -> str:
    """Format a benchmark-relative percentage string."""
    number = float(cast("float", value))
    if np.isnan(number):
        return "-"
    return f"{round(number, 2)}%"


def _benchmark_rows(
    strategy: FloatArray,
    benchmark: FloatArray,
    rf: object,
    *,
    periods_per_year: float,
) -> dict[str, object]:
    """Return the benchmark-relative rows for one strategy column."""
    rf_scalar = _rf_scalar(rf)
    correlation_value = core_metrics.correlation(strategy, benchmark)
    sensitivity = core_metrics.beta(strategy, benchmark)
    return {
        "R^2": core_metrics.r_squared(strategy, benchmark),
        "Information Ratio": core_metrics.information_ratio(strategy, benchmark),
        "Beta": _greek_text(0.0 if np.isnan(sensitivity) else sensitivity),
        "Alpha": _greek_text(
            core_metrics.alpha(strategy, benchmark, annualization=periods_per_year)
        ),
        "Correlation": _percent_text(correlation_value),
        "Treynor Ratio": (
            "0%"
            if np.isnan(sensitivity) or sensitivity == 0.0
            else _percent_text(
                core_metrics.treynor_ratio(
                    strategy,
                    benchmark,
                    rf_scalar,
                    annualization=periods_per_year,
                )
            )
        ),
    }


def _strategy_series(returns: object) -> pd.Series:
    """Validate and normalize the strategy input to one Series."""
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            msg = "metrics_table supports a Series or a single-column DataFrame"
            raise ValueError(msg)
        series = returns.iloc[:, 0]
    elif isinstance(returns, pd.Series):
        series = returns
    else:
        msg = f"Input data must be pandas Series or DataFrame, got {type(returns).__name__}"
        raise TypeError(msg)
    if len(series) == 0:
        msg = "Input data cannot be empty"
        raise ValueError(msg)
    index = _naive_index(series)
    result = series.copy()
    result.index = index
    return result


def _benchmark_series(benchmark: object) -> pd.Series | None:
    """Validate and normalize an optional benchmark to one Series."""
    if benchmark is None:
        return None
    if isinstance(benchmark, str):
        msg = "ticker strings are not part of the numeric API; pass a return series"
        raise ValueError(msg)  # noqa: TRY004
    if isinstance(benchmark, pd.DataFrame):
        if benchmark.shape[1] != 1:
            msg = "benchmark must be a Series or a single-column DataFrame"
            raise ValueError(msg)
        series = benchmark.iloc[:, 0]
    elif isinstance(benchmark, pd.Series):
        series = benchmark
    else:
        msg = f"benchmark must be a pandas Series or DataFrame, got {type(benchmark).__name__}"
        raise TypeError(msg)
    index = _naive_index(series)
    result = series.copy()
    result.index = index
    return result


def _table_rows(
    has_drawdowns: bool,
    *,
    compounded: bool = True,
    full: bool = False,
    has_benchmark: bool = False,
) -> list[str]:
    """Return the table row order for the selected mode."""
    template = _FULL_ROWS if full else _BASIC_ROWS
    rows = [
        "Total Return" if not compounded and row == "Cumulative Return" else row for row in template
    ]
    if full and not has_benchmark:
        rows = [row for row in rows if row not in _BENCHMARK_ROWS]
    if not has_drawdowns:
        rows = [row for row in rows if row != "Avg. Drawdown"]
        rows = [row for row in rows if row != "Avg. Drawdown Days"]
        rows.extend(_EMPTY_DRAWDOWN_ROWS)
    return rows


def _assemble_table(
    columns: list[dict[str, object]],
    names: list[str],
    dates: DateArray,
    rf: object,
    *,
    has_drawdowns: bool,
    compounded: bool = True,
    full: bool = False,
) -> pd.DataFrame:
    """Assemble and format the table rows."""
    start = pd.Timestamp(dates[0]).strftime("%Y-%m-%d")
    end = pd.Timestamp(dates[-1]).strftime("%Y-%m-%d")
    rate_percent = float(np.multiply(_rf_scalar(rf), 100.0))
    table: dict[str, list[object]] = {}
    for row in _table_rows(
        has_drawdowns,
        compounded=compounded,
        full=full,
        has_benchmark=len(columns) > 1,
    ):
        values: list[Any]
        if row == "Start Period":
            values = [start for _ in columns]
        elif row == "End Period":
            values = [end for _ in columns]
        elif row == "Risk-Free Rate":
            values = [_format_metric(rate_percent) for _ in columns]
        elif row in ("Cumulative Return", "Total Return"):
            source = "Cumulative Return" if row == "Total Return" else row
            values = [_format_total(column.get(source, "-")) for column in columns]
        else:
            values = [_format_metric(column.get(row, "-")) for column in columns]
        table[row] = values
    frame = pd.DataFrame.from_dict(table, orient="index", columns=names)
    if len(names) > 1:
        frame = frame[[names[1], names[0]]]
    return frame.astype(object)


def metrics_table(
    returns: pd.Series | pd.DataFrame,
    benchmark: pd.Series | pd.DataFrame | None = None,
    rf: object = 0.0,
    mode: Literal["basic", "full"] = "basic",
    *,
    sep: bool = False,  # noqa: ARG001
    compounded: bool = True,
    periods_per_year: int = 252,
    prepare_returns: bool = True,  # noqa: ARG001
    match_dates: bool = True,
    display: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Build the quantstats 0.0.86 performance table.

    The table matches ``quantstats.reports.metrics(..., display=False)``: the
    same rows in the same order, and ``Benchmark``/``Strategy`` columns when a
    benchmark is supplied.  ``mode="basic"`` emits the 39-row summary;
    ``mode="full"`` emits the 75-row table (81 rows with a benchmark).
    Non-finite strategy values are treated as missing and filled
    with zero, consistent with the report's fill convention.

    Args:
        returns: Strategy simple returns.
        benchmark: Optional benchmark returns (or price levels).
        rf: Annualized scalar risk-free rate or rate series.
        mode: ``"basic"`` or ``"full"``.
        sep: Accepted for signature compatibility; separator rows are omitted.
        compounded: Compound returns in cumulative and window rows.
        periods_per_year: Periods per year for annualization.
        prepare_returns: Accepted for compatibility; the numeric report
            computes the strategy from the raw returns.
        match_dates: Drop missing strategy rows and align the common start.
        display: Pass ``False`` for numeric output.
        **kwargs: ``strategy_title`` and ``benchmark_title`` rename the columns.

    Returns:
        A DataFrame with metric names as the index and one or two columns.

    Raises:
        NotImplementedError: For an unsupported ``mode`` or ``display=True``.
        TypeError: For non-pandas input.
        ValueError: For multi-column strategy frames or ticker benchmarks.
    """
    normalized_mode = str(mode).lower()
    if normalized_mode not in {"basic", "full"}:
        msg = f"unsupported mode {mode!r}; expected 'basic' or 'full'"
        raise NotImplementedError(msg)
    if display:
        msg = "pass display=False for the numeric table"
        raise NotImplementedError(msg)
    full = normalized_mode == "full"
    strategy_title = str(kwargs.get("strategy_title", "Strategy"))
    benchmark_title = str(kwargs.get("benchmark_title", "Benchmark"))
    strategy = _strategy_series(returns)
    benchmark_series = _benchmark_series(benchmark)
    strategy_dates = strategy.index.to_numpy(dtype="datetime64[ns]")
    if benchmark_series is not None:
        aligned = core_periods.align_benchmark_returns(
            _values(strategy),
            strategy_dates,
            _values(benchmark_series),
            benchmark_series.index.to_numpy(dtype="datetime64[ns]"),
            match_dates=match_dates,
        )
    else:
        aligned = core_periods.align_benchmark_returns(
            _values(strategy), strategy_dates, match_dates=match_dates
        )
    if aligned.values.size == 0:  # noqa: PD011
        msg = "Input data cannot be empty"
        raise ValueError(msg)
    periods = float(periods_per_year)
    smart_penalty: float | None = None
    if full:
        strategy_column = np.array(aligned.values, dtype=np.float64, copy=True)
        strategy_column[np.isinf(strategy_column)] = np.nan
        strategy_column[np.isnan(strategy_column)] = 0.0
        strategy_rate = _rate(rf, pd.DatetimeIndex(aligned.dates), periods)
        smart_penalty = core_metrics.autocorr_penalty(
            core_returns.excess_returns(strategy_column, strategy_rate, annualization=periods)
        )
    columns = [
        _column_metrics(
            aligned.values,
            aligned.dates,
            rf,
            compounded=compounded,
            periods_per_year=periods,
            full=full,
            smart_penalty=smart_penalty,
        )
    ]
    names = [strategy_title]
    if aligned.benchmark is not None:
        columns.append(
            _column_metrics(
                aligned.benchmark,
                aligned.dates,
                rf,
                compounded=compounded,
                periods_per_year=periods,
                full=full,
                smart_penalty=smart_penalty,
            )
        )
        names.append(benchmark_title)
        if full:
            relative = _benchmark_rows(
                np.nan_to_num(aligned.values, nan=0.0),
                np.nan_to_num(aligned.benchmark, nan=0.0),
                rf,
                periods_per_year=periods,
            )
            columns[0].update(relative)
            columns[1].update(
                {
                    row: value
                    for row, value in relative.items()
                    if row in ("R^2", "Information Ratio")
                }
                | dict.fromkeys(("Beta", "Alpha", "Correlation", "Treynor Ratio"), "-")
            )
    return _assemble_table(
        columns,
        names,
        aligned.dates,
        rf,
        has_drawdowns="Avg. Drawdown" in columns[0],
        compounded=compounded,
        full=full,
    )
