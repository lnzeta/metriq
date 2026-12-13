# ruff: noqa: T201, UP007, UP045
"""ffn 1.4.1-compatible containers over the metriq engine.

The module maps pandas inputs to :mod:`metriq.core`, then assembles the
compatibility containers and display helpers. No performance formula,
resampling loop, cache, or drawdown loop lives here.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Literal, Optional, Union, cast

import numpy as np
import pandas as pd
from pandas.core.base import PandasObject

from metriq.core import drawdown as core_drawdown
from metriq.core import metrics as core_metrics
from metriq.core import periods as core_periods
from metriq.core import returns as core_returns
from metriq.core.dates import infer_annualization, typical_spacing_days

type Rf = Union[float, np.floating[Any], pd.Series]
type ResampleFreq = Literal["day", "month", "year"]

TRADING_DAYS_PER_YEAR = 252

_STATISTICS: tuple[tuple[Optional[str], Optional[str], Optional[str]], ...] = (
    ("start", "Start", "dt"),
    ("end", "End", "dt"),
    ("rf", "Risk-free rate", "p"),
    (None, None, None),
    ("total_return", "Total Return", "p"),
    ("cagr", "CAGR", "p"),
    ("max_drawdown", "Max Drawdown", "p"),
    ("calmar", "Calmar Ratio", "n"),
    (None, None, None),
    ("mtd", "MTD", "p"),
    ("three_month", "3m", "p"),
    ("six_month", "6m", "p"),
    ("ytd", "YTD", "p"),
    ("one_year", "1Y", "p"),
    ("three_year", "3Y (ann.)", "p"),
    ("five_year", "5Y (ann.)", "p"),
    ("ten_year", "10Y (ann.)", "p"),
    ("incep", "Since Incep. (ann.)", "p"),
    (None, None, None),
    ("daily_sharpe", "Daily Sharpe", "n"),
    ("daily_sortino", "Daily Sortino", "n"),
    ("daily_mean", "Daily Mean (ann.)", "p"),
    ("daily_vol", "Daily Vol (ann.)", "p"),
    ("daily_skew", "Daily Skew", "n"),
    ("daily_kurt", "Daily Kurt", "n"),
    ("best_day", "Best Day", "p"),
    ("worst_day", "Worst Day", "p"),
    (None, None, None),
    ("monthly_sharpe", "Monthly Sharpe", "n"),
    ("monthly_sortino", "Monthly Sortino", "n"),
    ("monthly_mean", "Monthly Mean (ann.)", "p"),
    ("monthly_vol", "Monthly Vol (ann.)", "p"),
    ("monthly_skew", "Monthly Skew", "n"),
    ("monthly_kurt", "Monthly Kurt", "n"),
    ("best_month", "Best Month", "p"),
    ("worst_month", "Worst Month", "p"),
    (None, None, None),
    ("yearly_sharpe", "Yearly Sharpe", "n"),
    ("yearly_sortino", "Yearly Sortino", "n"),
    ("yearly_mean", "Yearly Mean", "p"),
    ("yearly_vol", "Yearly Vol", "p"),
    ("yearly_skew", "Yearly Skew", "n"),
    ("yearly_kurt", "Yearly Kurt", "n"),
    ("best_year", "Best Year", "p"),
    ("worst_year", "Worst Year", "p"),
    (None, None, None),
    ("avg_drawdown", "Avg. Drawdown", "p"),
    ("avg_drawdown_days", "Avg. Drawdown Days", "n"),
    ("avg_up_month", "Avg. Up Month", "p"),
    ("avg_down_month", "Avg. Down Month", "p"),
    ("win_year_perc", "Win Year %", "p"),
    ("twelve_month_win_perc", "Win 12m %", "p"),
)

_MONTH_COLUMNS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
    "YTD",
)
_DEFAULTS: dict[str, object] = {
    "daily_mean": np.nan,
    "daily_vol": np.nan,
    "daily_sharpe": np.nan,
    "daily_sortino": np.nan,
    "best_day": np.nan,
    "worst_day": np.nan,
    "total_return": np.nan,
    "cagr": np.nan,
    "incep": np.nan,
    "drawdown": np.nan,
    "max_drawdown": np.nan,
    "drawdown_details": np.nan,
    "daily_skew": np.nan,
    "daily_kurt": np.nan,
    "monthly_returns": np.nan,
    "avg_drawdown": np.nan,
    "avg_drawdown_days": np.nan,
    "monthly_mean": np.nan,
    "monthly_vol": np.nan,
    "monthly_sharpe": np.nan,
    "monthly_sortino": np.nan,
    "best_month": np.nan,
    "worst_month": np.nan,
    "mtd": np.nan,
    "three_month": np.nan,
    "pos_month_perc": np.nan,
    "avg_up_month": np.nan,
    "avg_down_month": np.nan,
    "monthly_skew": np.nan,
    "monthly_kurt": np.nan,
    "six_month": np.nan,
    "yearly_returns": np.nan,
    "ytd": np.nan,
    "one_year": np.nan,
    "yearly_mean": np.nan,
    "yearly_vol": np.nan,
    "yearly_sharpe": np.nan,
    "yearly_sortino": np.nan,
    "best_year": np.nan,
    "worst_year": np.nan,
    "three_year": np.nan,
    "win_year_perc": np.nan,
    "twelve_month_win_perc": np.nan,
    "yearly_skew": np.nan,
    "yearly_kurt": np.nan,
    "five_year": np.nan,
    "ten_year": np.nan,
    "calmar": np.nan,
    "return_table": {},
}


def _is_scalar_rf(rf: object) -> bool:
    """Return whether a risk-free value is an annualized scalar."""
    return isinstance(rf, (float, np.floating))


def _validate_prices_index(prices: Union[pd.Series, pd.DataFrame]) -> None:
    """Require a monotonic increasing DatetimeIndex."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        msg = f"prices must have a DatetimeIndex, got {type(prices.index).__name__}"
        raise TypeError(msg)
    if prices.index.tz is not None:
        msg = "metriq.adapters.ffn does not support timezone-aware indexes"
        raise ValueError(msg)
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be monotonic increasing")


def _endpoint_index(
    labels: np.ndarray,
    alias: str,
    name: Optional[object],
    dtype: Any,
) -> pd.DatetimeIndex:
    """Build a DatetimeIndex and attach a pandas frequency when regular."""
    index = pd.DatetimeIndex(np.asarray(labels).astype(dtype), name=name)
    with contextlib.suppress(ValueError):
        index.freq = pd.tseries.frequencies.to_offset(alias)
    return index


def _resampled_series(prices: pd.Series, freq: ResampleFreq) -> pd.Series:
    """Resample a price Series to calendar boundaries using the core engine."""
    result = core_periods.resampled_last(
        prices.to_numpy(dtype=np.float64, na_value=np.nan),
        prices.index.to_numpy(dtype="datetime64[ns]"),
        freq,
    )
    if freq == "day":
        observed = ~np.isnan(result.data)
        labels = result.labels[observed]
        values = result.data[observed]
    else:
        labels = result.labels
        values = result.data
    alias = {"day": "D", "month": "ME", "year": "YE"}[freq]
    index = _endpoint_index(labels, alias, prices.index.name, prices.index.dtype)
    return pd.Series(values, index=index, name=prices.name)


def _riskfree_returns(rf: pd.Series, target: pd.Index, freq: ResampleFreq) -> np.ndarray:
    """Return risk-free returns aligned to an asset period index."""
    if freq == "day":
        endpoint = _resampled_series(rf, "day").reindex(target)
        values = endpoint.to_numpy(dtype=np.float64, na_value=np.nan)
        return core_returns.simple_returns_unchecked(values)
    endpoint = _resampled_series(rf, freq)
    values = endpoint.to_numpy(dtype=np.float64, na_value=np.nan)
    rates = core_returns.simple_returns_unchecked(values)
    series = pd.Series(rates, index=endpoint.index, name=endpoint.name)
    return series.reindex(target).to_numpy(dtype=np.float64, na_value=np.nan)


def _metric_values(values: object) -> np.ndarray:
    """Return metric inputs with infinite returns treated as missing.

    A zero price followed by a positive price produces an infinite simple
    return.  The ffn adapter accepts such curves, but the core metric helpers
    require finite inputs, so those observations are treated as missing for
    the metric calculations only.  Containers such as ``returns`` keep the
    infinite value for ffn compatibility.
    """
    array = np.asarray(values, dtype=np.float64)
    return np.where(np.isinf(array), np.nan, array)


def _fmtp(number: object) -> str:
    """Format a return as a percentage, or ``-`` when missing."""
    if pd.isna(number):
        return "-"
    return format(cast("float", number), ".2%")


def _fmtpn(number: object) -> str:
    """Format a percentage without the percent sign."""
    if pd.isna(number):
        return "-"
    return format(cast("float", number), ".2%")[:-1]


def _fmtn(number: object) -> str:
    """Format a number to two decimals."""
    if pd.isna(number):
        return "-"
    return format(cast("float", number), ".2f")


def _quote_csv_field(text: str, sep: str) -> str:
    """Escape a CSV header field without changing separators or formatting."""
    if (sep and sep in text) or any(char in text for char in '"\r\n'):
        return f'"{text.replace('"', '""')}"'
    return text


def _format_stat(value: object, kind: Optional[str]) -> object:
    """Format one statistic according to its ffn format character."""
    if kind is None:
        return value
    if kind == "p":
        return _fmtp(value)
    if kind == "n":
        return _fmtn(value)
    if kind == "dt":
        return cast("pd.Timestamp", value).strftime("%Y-%m-%d")
    msg = f"unsupported format {kind}"
    raise NotImplementedError(msg)


def _require_matplotlib() -> None:
    """Raise a clear error when plotting support is unavailable."""
    try:
        import matplotlib as mpl  # noqa: F401, PLC0415
    except ImportError as exc:  # pragma: no cover - optional dependency
        msg = "matplotlib is required for ffn adapter plotting; install matplotlib to use it"
        raise ImportError(msg) from exc


def _print_table(headers: list[str], rows: list[list[object]]) -> None:
    """Print a simple aligned table without a tabulate dependency."""
    import itertools  # noqa: PLC0415

    width_count = len(headers)
    cells = [
        list(
            itertools.islice(
                itertools.chain((str(cell) for cell in row), itertools.repeat("")), width_count
            )
        )
        for row in rows
    ]
    widths = [len(header) for header in headers]
    for row in cells:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row, strict=True)]
    print("  ".join(header.ljust(width) for header, width in zip(headers, widths, strict=True)))
    print("  ".join("".ljust(width, "-") for width in widths))
    for row in cells:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))


class PerformanceStats:
    """ffn-compatible performance container computed through the metriq core.

    Args:
        prices: Price levels with a monotonic increasing DatetimeIndex.
        rf: Annualized risk-free scalar or risk-free *price* series.
        annualization_factor: Explicit periods per year, or None to infer.

    Raises:
        ValueError: If no usable price remains.
        TypeError: If the input does not carry a DatetimeIndex.
    """

    def __init__(
        self,
        prices: pd.Series,
        rf: Rf = 0.0,
        annualization_factor: Optional[float] = None,
    ) -> None:
        """Validate prices and calculate the initial statistics."""
        _validate_prices_index(prices)
        if prices.dropna().empty:
            raise ValueError("Input prices must contain at least one usable value.")
        self.prices = prices
        self.name = prices.name
        self._start = prices.index[0]
        self._end = prices.index[-1]
        self.rf = rf
        self._annualization_factor_override = annualization_factor
        self.annualization_factor = (
            TRADING_DAYS_PER_YEAR if annualization_factor is None else annualization_factor
        )
        self._update(self.prices)

    def set_riskfree_rate(self, rf: Rf) -> None:
        """Set the risk-free rate and recalculate every statistic."""
        updated = _copy(self)
        updated.rf = rf
        updated._update(updated.prices)  # noqa: SLF001
        self.__dict__.update(updated.__dict__)

    def set_date_range(self, start: Any = None, end: Any = None) -> None:
        """Recalculate statistics over a selected date range."""
        first = self._start if start is None else pd.to_datetime(start)
        last = self._end if end is None else pd.to_datetime(end)
        prices = self.prices.loc[first:last]
        if prices.dropna().empty:
            raise ValueError("The selected date range contains no usable data.")
        self._update(prices)

    def _stats(self) -> list[tuple[Optional[str], Optional[str], Optional[str]]]:
        """Return the statistic definitions used by display and CSV output."""
        return list(_STATISTICS)

    def _update(self, obj: pd.Series) -> None:
        """Recalculate statistics and derived containers for ``obj``."""
        self._calculate(obj)
        self.return_table = pd.DataFrame(self.return_table).T
        if len(self.return_table.columns) == 13:  # noqa: PLR2004
            self.return_table.columns = list(_MONTH_COLUMNS)
        self.lookback_returns = pd.Series(
            [
                self.mtd,
                self.three_month,
                self.six_month,
                self.ytd,
                self.one_year,
                self.three_year,
                self.five_year,
                self.ten_year,
                self.cagr,
            ],
            ["mtd", "3m", "6m", "ytd", "1y", "3y", "5y", "10y", "incep"],
        )
        self.lookback_returns.name = self.name
        self.stats = self._create_stats_series()

    def _create_stats_series(self) -> pd.Series:
        """Build the ordered statistic Series, omitting non-scalar rf rows."""
        short_names: list[str] = []
        values: list[object] = []
        for key, _label, _kind in self._stats():
            if key is None or (key == "rf" and not _is_scalar_rf(self.rf)):
                continue
            short_names.append(key)
            values.append(getattr(self, key))
        return pd.Series(values, short_names)

    def _set_containers(self, obj: pd.Series) -> None:
        """Store full-period start/end and resampled price containers."""
        self.start = obj.index[0]
        self.end = obj.index[-1]
        observed_prices = obj.dropna()
        if len(observed_prices) > 1:
            self.start = observed_prices.index[0]
            self.end = observed_prices.index[-1]
            self.total_return = core_metrics.total_return(
                observed_prices.to_numpy(dtype=np.float64, na_value=np.nan)
            )
        self.daily_prices = _resampled_series(obj, "day")
        self.monthly_prices = _resampled_series(obj, "month")
        self.yearly_prices = _resampled_series(obj, "year")

    def _set_period_to_date(self) -> None:
        """Populate month-to-date and year-to-date returns."""
        self.mtd = core_periods.period_to_date_return(
            self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan),
            self.daily_prices.index.to_numpy(dtype="datetime64[ns]"),
            "month",
            fallback="first",
        )
        self.ytd = core_periods.period_to_date_return(
            self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan),
            self.daily_prices.index.to_numpy(dtype="datetime64[ns]"),
            "year",
            fallback="first",
        )

    def _set_returns(self) -> None:
        """Store daily simple and log returns from the resampled prices."""
        values = self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        self.returns = pd.Series(
            core_returns.simple_returns_unchecked(values),
            index=self.daily_prices.index,
            name=self.daily_prices.name,
        )
        self.log_returns = pd.Series(
            core_returns.log_returns_unchecked(values),
            index=self.daily_prices.index,
            name=self.daily_prices.name,
        )

    def _set_frequency(self) -> None:
        """Infer the annualization factor and typical observation spacing."""
        dates = self.daily_prices.index.to_numpy(dtype="datetime64[ns]")
        self._typical_period = typical_spacing_days(dates)
        if self._annualization_factor_override is None:
            inferred = infer_annualization(dates)
            if inferred is not None:
                self.annualization_factor = inferred

    def _rf_values(self, freq: ResampleFreq, target: pd.Index) -> object:
        """Return scalar or aligned return-series risk-free values."""
        if _is_scalar_rf(self.rf):
            return self.rf
        return _riskfree_returns(cast("pd.Series", self.rf), target, freq)

    def _calculate_daily(self) -> None:
        """Calculate daily statistics for daily-or-finer samples."""
        if not self._typical_period < 2:  # noqa: PLR2004
            return
        returns = _metric_values(self.returns)
        self.daily_mean = core_metrics.mean_return(returns, annualization=self.annualization_factor)
        self.daily_vol = core_metrics.volatility(returns, annualization=self.annualization_factor)
        rf = self._rf_values("day", self.daily_prices.index)
        self.daily_sharpe = core_metrics.sharpe(
            returns,
            rf,
            annualization=self.annualization_factor,
            zero_risk="inf",
            dispersion="range",
        )
        self.daily_sortino = core_metrics.sortino(
            returns,
            rf,
            annualization=self.annualization_factor,
            zero_risk="inf",
        )
        self.best_day = core_metrics.best(returns)
        self.worst_day = core_metrics.worst(returns)

    def _calculate_growth_and_drawdown(self) -> None:
        """Calculate CAGR, drawdown containers, and Calmar."""
        prices = self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        dates = self.daily_prices.index.to_numpy(dtype="datetime64[ns]")
        self.cagr = core_metrics.cagr(prices, dates, kind="prices")
        self.incep = self.cagr
        result = core_drawdown.drawdown_result(
            prices, dates, baseline="running_max", episode_policy="recovery"
        )
        self.drawdown = pd.Series(
            result.series, index=self.daily_prices.index, name=self.daily_prices.name
        )
        observed = result.series[~np.isnan(result.series)]
        self.max_drawdown = float(observed.min()) if observed.size else float("nan")
        self.drawdown_details = self._drawdown_details(result)
        if self.drawdown_details is not None:
            self.avg_drawdown = core_drawdown.avg_drawdown(result.episodes)
            self.avg_drawdown_days = core_drawdown.avg_drawdown_days(result.episodes)
        self.calmar = core_metrics.calmar(prices, dates, kind="prices")

    def _drawdown_details(self, result: core_drawdown.DrawdownResult) -> Optional[pd.DataFrame]:
        """Format drawdown episodes as the details table."""
        episodes = result.episodes
        if len(episodes) == 0:
            return None
        index = self.daily_prices.index
        return pd.DataFrame(
            {
                "Start": index[episodes.start_indices],
                "End": index[episodes.end_indices],
                "Length": episodes.length_days,
                "drawdown": episodes.depth,
            },
            dtype=object,
        )

    def _calculate_daily_moments(self) -> None:
        """Calculate daily skew and kurtosis when spacing allows."""
        if self._typical_period <= 2:  # noqa: PLR2004
            returns = _metric_values(self.returns)
            self.daily_skew = core_metrics.skew(returns)
            if bool(np.logical_and(~np.isnan(returns), returns != 0).any()):
                self.daily_kurt = core_metrics.kurtosis(returns)

    def _calculate_monthly_stats(self) -> bool:
        """Calculate monthly statistics; return False when ffn stops early."""
        if not self._typical_period < 32:  # noqa: PLR2004
            return True
        prices = self.monthly_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        returns = core_returns.simple_returns_unchecked(prices)
        metric_returns = _metric_values(returns)
        self.monthly_mean = core_metrics.mean_return(metric_returns, annualization=12.0)
        self.monthly_vol = core_metrics.volatility(metric_returns, annualization=12.0)
        rf = self._rf_values("month", self.monthly_prices.index)
        self.monthly_sharpe = core_metrics.sharpe(
            metric_returns, rf, annualization=12.0, zero_risk="inf", dispersion="range"
        )
        self.monthly_sortino = core_metrics.sortino(
            metric_returns, rf, annualization=12.0, zero_risk="inf"
        )
        self.best_month = core_metrics.best(metric_returns)
        self.worst_month = core_metrics.worst(metric_returns)
        self.pos_month_perc = core_metrics.positive_share(metric_returns, exclude_first=True)
        self.avg_up_month = core_metrics.avg_up_return(metric_returns)
        self.avg_down_month = core_metrics.avg_down_return(metric_returns)
        self._set_return_table(returns)
        if len(returns) < 4:  # noqa: PLR2004
            return False
        self.monthly_skew = core_metrics.skew(metric_returns)
        if bool(np.logical_and(~np.isnan(metric_returns), metric_returns != 0).any()):
            self.monthly_kurt = core_metrics.kurtosis(metric_returns)
        return True

    def _set_return_table(self, returns: np.ndarray) -> None:
        """Format the monthly return table with the first partial month."""
        first = core_returns.simple_returns_unchecked(
            np.array([self.daily_prices.iloc[0], self.monthly_prices.iloc[0]], dtype=np.float64)
        )[-1]
        table_returns = np.array(returns, dtype=np.float64, copy=True)
        table_returns[0] = first
        table = core_periods.return_table_from_monthly_returns(
            table_returns,
            self.monthly_prices.index.to_numpy(dtype="datetime64[ns]"),
        )
        frame = pd.DataFrame(
            table.months,
            index=pd.Index(table.years, dtype=np.int64),
            columns=pd.RangeIndex(1, 13),
        )
        frame[13] = table.ytd
        self.return_table = frame.T

    def _calculate_rolling_lookbacks(self) -> bool:
        """Calculate 3m/6m lookbacks; return False when ffn stops early."""
        dates = self.daily_prices.index.to_numpy(dtype="datetime64[ns]")
        prices = self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        if self._typical_period < 93:  # noqa: PLR2004
            value = core_periods.lookback_return(prices, dates, 3)
            if np.isnan(value):
                return False
            self.three_month = float(value)
        if self._typical_period < 185:  # noqa: PLR2004
            value = core_periods.lookback_return(prices, dates, 6)
            if np.isnan(value):
                return False
            self.six_month = float(value)
        return True

    def _calculate_yearly_stats(self) -> bool:
        """Calculate yearly statistics; return False when ffn stops early."""
        yearly = core_returns.simple_returns_unchecked(
            self.yearly_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        )
        if not self._typical_period < 367:  # noqa: PLR2004
            return True
        self.yearly_returns = pd.Series(
            yearly, index=self.yearly_prices.index, name=self.yearly_prices.name
        )
        if len(yearly) < 2:  # noqa: PLR2004
            return False
        metric_yearly = _metric_values(yearly)
        self._set_one_year()
        self.yearly_mean = core_metrics.mean_return(metric_yearly, annualize=False)
        self.yearly_vol = core_metrics.volatility(metric_yearly, annualize=False)
        rf = self._rf_values("year", self.yearly_prices.index)
        if self.yearly_vol > 0:
            self.yearly_sharpe = core_metrics.sharpe(
                metric_yearly, rf, annualization=1.0, zero_risk="inf", dispersion="range"
            )
        self.yearly_sortino = core_metrics.sortino(
            metric_yearly, rf, annualization=1.0, zero_risk="inf"
        )
        self.best_year = core_metrics.best(metric_yearly)
        self.worst_year = core_metrics.worst(metric_yearly)
        self.win_year_perc = core_metrics.win_year_rate(
            metric_yearly, exclude_first=True, denominator="all"
        )
        if self.monthly_returns.size > 12:  # noqa: PLR2004
            self.twelve_month_win_perc = core_metrics.twelve_month_win_rate(
                self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan),
                self.daily_prices.index.to_numpy(dtype="datetime64[ns]"),
                resampled=True,
            )
        return True

    def _set_one_year(self) -> None:
        """Populate the trailing one-year return when a denominator exists."""
        value = core_periods.lookback_return(
            self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan),
            self.daily_prices.index.to_numpy(dtype="datetime64[ns]"),
            12,
        )
        if not np.isnan(value):
            self.one_year = float(value)

    def _calculate_long_lookbacks(self, yearly: np.ndarray) -> None:
        """Calculate yearly moments and 3/5/10-year annualized lookbacks."""
        prices = self.daily_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        dates = self.daily_prices.index.to_numpy(dtype="datetime64[ns]")
        metric_yearly = _metric_values(yearly)
        if self._typical_period < 1097:  # noqa: PLR2004
            if len(yearly) < 3:  # noqa: PLR2004
                return
            self.three_year = core_metrics.anchored_cagr(prices, dates, 3)
        if self._typical_period < 367:  # noqa: PLR2004
            if len(yearly) < 4:  # noqa: PLR2004
                return
            self.yearly_skew = core_metrics.skew(metric_yearly)
            if bool(np.logical_and(~np.isnan(metric_yearly), metric_yearly != 0).any()):
                self.yearly_kurt = core_metrics.kurtosis(metric_yearly)
        if self._typical_period < 1828:  # noqa: PLR2004
            if len(yearly) < 5:  # noqa: PLR2004
                return
            self.five_year = core_metrics.anchored_cagr(prices, dates, 5)
        if self._typical_period < 3654:  # noqa: PLR2004
            if len(yearly) < 10:  # noqa: PLR2004
                return
            self.ten_year = core_metrics.anchored_cagr(prices, dates, 10)

    def _calculate(self, obj: pd.Series) -> None:  # noqa: PLR0911
        """Populate every statistic, following ffn's early-return sequence."""
        self.__dict__.update(_DEFAULTS)
        if len(obj) == 0:
            return
        self._set_containers(obj)
        if len(self.daily_prices) == 1:
            return
        self._set_period_to_date()
        self._set_returns()
        if len(self.returns) < 2:  # noqa: PLR2004  # pragma: no cover
            return  # pragma: no cover
        self._set_frequency()
        self._calculate_daily()
        self._calculate_growth_and_drawdown()
        if len(self.returns) < 4:  # noqa: PLR2004
            return
        self._calculate_daily_moments()
        self.monthly_returns = pd.Series(
            core_returns.simple_returns_unchecked(
                self.monthly_prices.to_numpy(dtype=np.float64, na_value=np.nan)
            ),
            index=self.monthly_prices.index,
            name=self.monthly_prices.name,
        )
        if len(self.monthly_returns) < 2:  # noqa: PLR2004
            return
        if not self._calculate_monthly_stats():
            return
        if not self._calculate_rolling_lookbacks():
            return
        yearly = core_returns.simple_returns_unchecked(
            self.yearly_prices.to_numpy(dtype=np.float64, na_value=np.nan)
        )
        if not self._calculate_yearly_stats():
            return
        self._calculate_long_lookbacks(yearly)

    def display(self) -> None:
        """Print an overview containing descriptive statistics."""
        print(f"Stats for {self.name} from {self.start} - {self.end}")
        if _is_scalar_rf(self.rf):
            print(f"Annual risk-free rate considered: {_fmtp(self.rf)}")
        print("Summary:")
        _print_table(
            ["Total Return", "Sharpe", "CAGR", "Max Drawdown"],
            [
                [
                    _fmtp(self.total_return),
                    _fmtn(self.daily_sharpe),
                    _fmtp(self.cagr),
                    _fmtp(self.max_drawdown),
                ]
            ],
        )
        print("\nAnnualized Returns:")
        _print_table(
            ["mtd", "3m", "6m", "ytd", "1y", "3y", "5y", "10y", "incep."],
            [
                [
                    _fmtp(self.mtd),
                    _fmtp(self.three_month),
                    _fmtp(self.six_month),
                    _fmtp(self.ytd),
                    _fmtp(self.one_year),
                    _fmtp(self.three_year),
                    _fmtp(self.five_year),
                    _fmtp(self.ten_year),
                    _fmtp(self.incep),
                ]
            ],
        )
        print("\nPeriodic:")
        _print_table(
            ["", "daily", "monthly", "yearly"],
            [
                [
                    "sharpe",
                    _fmtn(self.daily_sharpe),
                    _fmtn(self.monthly_sharpe),
                    _fmtn(self.yearly_sharpe),
                ],
                [
                    "mean",
                    _fmtp(self.daily_mean),
                    _fmtp(self.monthly_mean),
                    _fmtp(self.yearly_mean),
                ],
                [
                    "vol",
                    _fmtp(self.daily_vol),
                    _fmtp(self.monthly_vol),
                    _fmtp(self.yearly_vol),
                ],
                [
                    "skew",
                    _fmtn(self.daily_skew),
                    _fmtn(self.monthly_skew),
                    _fmtn(self.yearly_skew),
                ],
                [
                    "kurt",
                    _fmtn(self.daily_kurt),
                    _fmtn(self.monthly_kurt),
                    _fmtn(self.yearly_kurt),
                ],
                [
                    "best",
                    _fmtp(self.best_day),
                    _fmtp(self.best_month),
                    _fmtp(self.best_year),
                ],
                [
                    "worst",
                    _fmtp(self.worst_day),
                    _fmtp(self.worst_month),
                    _fmtp(self.worst_year),
                ],
            ],
        )
        print("\nDrawdowns:")
        _print_table(
            ["max", "avg", "# days"],
            [[_fmtp(self.max_drawdown), _fmtp(self.avg_drawdown), _fmtn(self.avg_drawdown_days)]],
        )
        print("\nMisc:")
        _print_table(
            ["", ""],
            [
                ["avg. up month", _fmtp(self.avg_up_month)],
                ["avg. down month", _fmtp(self.avg_down_month)],
                ["up year %", _fmtp(self.win_year_perc)],
                ["12m up %", _fmtp(self.twelve_month_win_perc)],
            ],
        )

    def display_monthly_returns(self) -> None:
        """Print the monthly return table."""
        headers = ["Year", *_MONTH_COLUMNS]
        rows: list[list[object]] = []
        for year in self.return_table.index:
            values = self.return_table.loc[year].to_numpy()
            rows.append([year, *[_fmtpn(value) for value in values]])
        _print_table(headers, rows)

    def display_lookback_returns(self) -> pd.Series:
        """Return lookback returns formatted as percentages."""
        return self.lookback_returns.map("{:,.2%}".format)

    def to_csv(self, sep: str = ",", path: Optional[str] = None) -> Optional[str]:
        """Return a CSV string or write it to ``path``."""
        data: list[str] = []
        data.append(sep.join(_quote_csv_field(field, sep) for field in ["Stat", str(self.name)]))
        for key, label, kind in self._stats():
            if key is None:
                data.append(sep.join(["", ""]))
                continue
            if key == "rf" and not _is_scalar_rf(self.rf):
                continue
            data.append(sep.join([cast("str", label), str(_format_stat(getattr(self, key), kind))]))
        if path is not None:
            with Path(path).open("w", newline="", encoding="utf-8") as handle:
                handle.write(os.linesep.join(data))
            return None
        return "\n".join(data)

    def _get_default_plot_title(self, freq: Optional[str], kind: str) -> str:
        """Return a default plot title."""
        if freq is None:
            return f"{self.name} {kind}"
        return f"{self.name} {freq} {kind}"

    def _get_series(self, _freq: Optional[str]) -> pd.Series:
        """Return the daily price series used by plotting helpers."""
        return self.daily_prices

    def plot(
        self,
        freq: Optional[str] = None,
        figsize: tuple[int, int] = (15, 5),
        title: Optional[str] = None,
        logy: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot the price series; requires matplotlib."""
        _require_matplotlib()
        if title is None:
            title = self._get_default_plot_title(freq, "Price Series")
        return self._get_series(freq).plot(figsize=figsize, title=title, logy=logy, **kwargs)

    def plot_histogram(
        self,
        freq: Optional[str] = None,
        figsize: tuple[int, int] = (15, 5),
        title: Optional[str] = None,
        bins: int = 20,
        **kwargs: Any,
    ) -> Any:
        """Plot a histogram of returns; requires matplotlib."""
        _require_matplotlib()
        if title is None:
            title = self._get_default_plot_title(freq, "Return Histogram")
        series = self.returns.dropna()
        axes = series.hist(bins=bins, figsize=figsize, density=True, **kwargs)
        axes.set_title(title)
        return series.plot(kind="kde")


class GroupStats(dict[str, PerformanceStats]):
    """ffn-compatible multi-series container and ``Result`` base class.

    Args:
        *prices: Price Series or DataFrames to compare.
        annualization_factor: Explicit periods per year, or None to infer.

    Raises:
        ValueError: If names are duplicated or any series has no usable price.
    """

    def __init__(
        self,
        *prices: Union[pd.Series, pd.DataFrame],
        annualization_factor: Optional[float] = None,
    ) -> None:
        """Validate and merge each input series before calculating children."""
        for price in prices:
            _validate_prices_index(price)
        self._annualization_factor_override = annualization_factor
        self._riskfree_rate: Rf = 0.0
        names: list[object] = []
        for price in prices:
            if isinstance(price, pd.DataFrame):
                names.extend(price.columns)
            elif isinstance(price, pd.Series):
                names.append(price.name)
            else:
                names.append(getattr(price, "name", "n/a"))
        self._names = names
        self._prices_full = _merge(*prices)
        self._prices = self._prices_full.dropna()
        self._prices = self._prices[self._names]
        self._prices_full = self._prices_full[self._names]
        if len(self._prices.columns) != len(set(self._prices.columns)):
            raise ValueError(
                "One or more data series provided",
                "have same name! Please provide unique names",
            )
        self._start = self._prices_full.first_valid_index()
        self._end = self._prices_full.last_valid_index()
        self._update(self._prices, self._prices_full)

    def __getitem__(self, key: object) -> Optional[PerformanceStats]:  # ty: ignore[incompatible-method-override]
        """Return a child by name or positional index."""
        if isinstance(key, int) and key not in self:
            key = self._names[key]
        return self.get(cast("str", key))

    def _update(self, data: pd.DataFrame, full_data: Optional[pd.DataFrame] = None) -> None:
        """Recalculate children and derived frames."""
        self._calculate(data, full_data)
        self._update_stats()

    def _calculate(self, data: pd.DataFrame, full_data: Optional[pd.DataFrame] = None) -> None:
        """Build one PerformanceStats per column from its own observations."""
        self.prices = data
        if full_data is None:
            full_data = data
        column: object
        for column in data.columns:
            series = full_data[column].dropna()
            self[cast("str", column)] = PerformanceStats(
                series,
                rf=self._riskfree_rate,
                annualization_factor=self._annualization_factor_override,
            )

    def _stats(self) -> list[tuple[Optional[str], Optional[str], Optional[str]]]:
        """Return display statistics with duplicated Sharpe/Sortino rows."""
        stats = list(_STATISTICS)
        stats[5:5] = [
            ("daily_sharpe", "Daily Sharpe", "n"),
            ("daily_sortino", "Daily Sortino", "n"),
        ]
        return stats

    def _update_stats(self) -> None:
        """Rebuild the lookback and statistic DataFrames."""
        self.lookback_returns = pd.DataFrame(
            {child.lookback_returns.name: child.lookback_returns for child in self.values()}
        )
        self.stats = pd.DataFrame({child.name: child.stats for child in self.values()})

    def set_riskfree_rate(self, rf: Rf) -> None:
        """Set the risk-free rate on every child and recalculate."""
        staged: dict[str, PerformanceStats] = {}
        for key in self._names:
            child = cast("PerformanceStats", self[key])
            updated = _copy(child)
            updated.set_riskfree_rate(rf)
            staged[cast("str", key)] = updated
        for key, child in staged.items():
            self[key] = child
        self._riskfree_rate = rf
        self._update_stats()

    def set_date_range(self, start: Any = None, end: Any = None) -> None:
        """Recalculate statistics over a selected date range."""
        first = self._start if start is None else pd.to_datetime(start)
        last = self._end if end is None else pd.to_datetime(end)
        prices = self._prices.loc[first:last]
        full_prices = self._prices_full.loc[first:last]
        if full_prices.count().eq(0).any():
            msg = "The selected date range contains no usable data for one or more series."
            raise ValueError(msg)
        self._update(prices, full_prices)

    def display(self) -> None:
        """Print a summary statistic table for every series."""
        headers = ["Stat", *[str(name) for name in self._names]]
        rows: list[list[object]] = []
        for key, label, kind in self._stats():
            if key is None:
                rows.append(["" for _ in range(len(headers))])
                continue
            row: list[object] = [label]
            for name in self._names:
                child = cast("PerformanceStats", self[name])
                raw = getattr(child, key)
                if key == "rf" and not _is_scalar_rf(raw):
                    row.append(np.nan)
                else:
                    row.append(_format_stat(raw, kind))
            rows.append(row)
        _print_table(headers, rows)

    def display_monthly_returns(self) -> None:
        """Print the monthly return table for each child."""
        for name in self._names:
            print(name)
            cast("PerformanceStats", self[name]).display_monthly_returns()

    def display_lookback_returns(self) -> pd.DataFrame:
        """Return lookback returns formatted as percentages."""
        return self.lookback_returns.apply(lambda column: column.map("{:,.2%}".format), axis=1)

    def to_csv(self, sep: str = ",", path: Optional[str] = None) -> Optional[str]:
        """Return a CSV string or write it to ``path``."""
        data: list[str] = []
        first_row = ["Stat", *[str(name) for name in self._names]]
        data.append(sep.join(_quote_csv_field(field, sep) for field in first_row))
        for key, label, kind in self._stats():
            if key is None:
                data.append(sep.join(["" for _ in range(len(first_row))]))
                continue
            row: list[object] = [label]
            for name in self._names:
                child = cast("PerformanceStats", self[name])
                raw = getattr(child, key)
                if key == "rf" and not _is_scalar_rf(raw):
                    raw = np.nan
                row.append(_format_stat(raw, kind))
            data.append(sep.join(str(cell) for cell in row))
        if path is not None:
            with Path(path).open("w", newline="", encoding="utf-8") as handle:
                handle.write(os.linesep.join(data))
            return None
        return "\n".join(data)

    def _get_default_plot_title(self, freq: Optional[str], kind: str) -> str:
        """Return a default plot title."""
        return kind if freq is None else f"{freq} {kind}"

    def _get_series(self, _freq: Optional[str]) -> pd.DataFrame:
        """Return the merged price frame used by plotting helpers."""
        return self.prices

    def plot(
        self,
        freq: Optional[str] = None,
        figsize: tuple[int, int] = (15, 5),
        title: Optional[str] = None,
        logy: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot the merged price frame; requires matplotlib."""
        _require_matplotlib()
        if title is None:
            title = self._get_default_plot_title(freq, "Equity Progression")
        return self._get_series(freq).plot(figsize=figsize, logy=logy, title=title, **kwargs)

    def plot_scatter_matrix(
        self,
        freq: Optional[str] = None,
        title: Optional[str] = None,
        figsize: tuple[int, int] = (10, 10),
        **kwargs: Any,
    ) -> Any:
        """Plot a return scatter matrix; requires matplotlib."""
        _require_matplotlib()
        if title is None:
            title = self._get_default_plot_title(freq, "Return Scatter Matrix")
        returns = cast("pd.DataFrame", to_returns(self.prices)).dropna()
        return pd.plotting.scatter_matrix(returns, figsize=figsize, **kwargs)

    def plot_histograms(
        self,
        freq: Optional[str] = None,
        title: Optional[str] = None,
        figsize: tuple[int, int] = (10, 10),
        **kwargs: Any,
    ) -> Any:
        """Plot return histograms; requires matplotlib."""
        _require_matplotlib()
        if title is None:
            title = self._get_default_plot_title(freq, "Return Histogram Matrix")
        returns = self.prices.dropna()
        return returns.hist(figsize=figsize, **kwargs)


def _copy(obj: PerformanceStats) -> PerformanceStats:
    """Shallow-copy a PerformanceStats instance."""
    import copy  # noqa: PLC0415

    return copy.copy(obj)


def _merge(*series: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
    """Merge Series and DataFrames side by side."""
    frames: list[pd.DataFrame] = []
    for item in series:
        if isinstance(item, pd.DataFrame):
            frames.append(item)
        elif isinstance(item, pd.Series):
            frames.append(pd.DataFrame({item.name: item}))
        else:
            raise NotImplementedError("Unsupported merge type")
    return pd.concat(frames, axis=1)


def calc_perf_stats(
    prices: pd.Series,
    risk_free_rate: Rf = 0.0,
    annualization_factor: float = 252,
) -> PerformanceStats:
    """Calculate ffn-compatible performance statistics for a price Series."""
    return PerformanceStats(prices, rf=risk_free_rate, annualization_factor=annualization_factor)


def calc_stats(
    prices: Union[pd.Series, pd.DataFrame],
    annualization_factor: Optional[float] = None,
) -> Union[PerformanceStats, GroupStats]:
    """Return PerformanceStats for a Series or GroupStats for a DataFrame."""
    if isinstance(prices, pd.Series):
        return PerformanceStats(prices, annualization_factor=annualization_factor)
    if isinstance(prices, pd.DataFrame):
        return GroupStats(
            *[prices[column] for column in prices.columns],
            annualization_factor=annualization_factor,
        )
    raise NotImplementedError("Unsupported type")


def to_returns(prices: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """Calculate simple returns from prices."""
    if isinstance(prices, pd.DataFrame):
        return pd.DataFrame(
            {
                column: core_returns.simple_returns_unchecked(
                    prices[column].to_numpy(dtype=np.float64, na_value=np.nan)
                )
                for column in prices.columns
            },
            index=prices.index,
        )
    return pd.Series(
        core_returns.simple_returns_unchecked(prices.to_numpy(dtype=np.float64, na_value=np.nan)),
        index=prices.index,
        name=prices.name,
    )


def to_drawdown_series(prices: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """Calculate a drawdown series from prices."""
    if isinstance(prices, pd.DataFrame):
        return pd.DataFrame(
            {
                column: core_drawdown.drawdown_series(
                    prices[column].to_numpy(dtype=np.float64, na_value=np.nan),
                    baseline="running_max",
                )
                for column in prices.columns
            },
            index=prices.index,
        )
    return pd.Series(
        core_drawdown.drawdown_series(
            prices.to_numpy(dtype=np.float64, na_value=np.nan), baseline="running_max"
        ),
        index=prices.index,
        name=prices.name,
    )


def calc_max_drawdown(prices: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """Calculate the maximum drawdown of prices."""
    if isinstance(prices, pd.DataFrame):
        return prices.apply(calc_max_drawdown)
    return core_drawdown.max_drawdown(
        prices.to_numpy(dtype=np.float64, na_value=np.nan), baseline="running_max"
    )


def calc_total_return(prices: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """Calculate the total return of prices."""
    if isinstance(prices, pd.DataFrame):
        return prices.apply(calc_total_return)
    return core_metrics.total_return(prices.to_numpy(dtype=np.float64, na_value=np.nan))


def extend_pandas() -> None:
    """Register the adapter's pandas accessors for drop-in compatibility."""
    setattr(PandasObject, "calc_perf_stats", calc_perf_stats)  # noqa: B010
    setattr(PandasObject, "calc_stats", calc_stats)  # noqa: B010
    setattr(PandasObject, "calc_max_drawdown", calc_max_drawdown)  # noqa: B010
    setattr(PandasObject, "calc_total_return", calc_total_return)  # noqa: B010
    setattr(PandasObject, "to_returns", to_returns)  # noqa: B010
    setattr(PandasObject, "to_drawdown_series", to_drawdown_series)  # noqa: B010
