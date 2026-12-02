"""Numpy payload builders for distribution, comparison, and monthly tables.

Adapters format these payloads as pandas DataFrames; the core returns plain
tuples, dictionaries, and one small frozen dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from metriq.core.dates import (
    month_codes,
    quarter_codes,
    year_codes,
)
from metriq.core.periods import MONTH_LABELS, group_bounds, grouped_returns, return_table
from metriq.core.types import DateArray, FloatArray, IntArray, as_datetime64_ns, as_float64_1d

type Aggregate = Literal["day", "week", "month", "quarter", "year"]

_IQR_MULTIPLIER = 1.5
_STD_MIN_OBSERVATIONS = 2
_DAY_PERIOD = "day"
_WEEK_PERIOD = "week"
_MONTH_PERIOD = "month"
_QUARTER_PERIOD = "quarter"
_YEAR_PERIOD = "year"
_PERCENT = 100.0
_DAYS_PER_WEEK = 7
_MONDAY_OFFSET = 3
_THURSDAY_ISO_WEEKDAY = 4
_JAN_4_OFFSET = 3
_QUANTILES = (5.0, 25.0, 50.0, 75.0, 95.0)


@dataclass(frozen=True, slots=True)
class MonthlyReturnsTable:
    """Year-by-month returns, optionally with end-of-year totals.

    Attributes:
        months: Column labels.  The first twelve are ``"Jan"`` through
            ``"Dec"``; ``"EOY"`` is appended when ``eoy`` is true.
        years: Sorted calendar years, one per row.
        values: Float matrix with shape ``(len(years), len(months))``.  Months
            with no observation are zero.
    """

    months: tuple[str, ...]
    years: tuple[int, ...]
    values: FloatArray


def monthly_returns_table(
    returns: object,
    dates: object,
    *,
    eoy: bool = True,
    compounded: bool = True,
) -> MonthlyReturnsTable:
    """Build the monthly return table.

    Returns are grouped by calendar month, placed into a year-by-month matrix
    with zero for unobserved months, and optionally extended with an ``EOY``
    column.  The EOY total compounds (or sums) every observed return in the
    year.

    Args:
        returns: 1D array-like of simple period returns.
        dates: Strictly increasing dates aligned with ``returns``.
        eoy: Append an end-of-year total column.
        compounded: Compound returns within periods and across the EOY row.

    Returns:
        A :class:`MonthlyReturnsTable` with month labels, years, and values.
    """
    table = return_table(returns, dates, compounded=compounded)
    values = table.months
    months = MONTH_LABELS
    if eoy:
        values = np.concatenate(
            (values, table.ytd[:, np.newaxis]),
            axis=1,
        )
        months = (*MONTH_LABELS, "EOY")
    return MonthlyReturnsTable(
        months=months,
        years=tuple(int(year) for year in table.years),
        values=np.ascontiguousarray(values, dtype=np.float64),
    )


def distribution_summary(
    returns: object,
    dates: object | None = None,
    *,
    compounded: bool = True,
) -> dict[str, float]:
    """Summarize distribution periods as flat float entries.

    The summary reports the underlying numeric statistics for daily and
    resampled returns, with keys named ``"<Period>_<stat>"`` for the periods
    ``Daily``, ``Weekly``, ``Monthly``, ``Quarterly``, and ``Yearly``. Each
    period contributes ``count``,
    ``mean``, ``std``, ``min``, ``q05``, ``q25``, ``median``, ``q75``,
    ``q95``, ``max``, ``lower_fence``, ``upper_fence``, ``outlier_count``,
    ``outlier_min``, and ``outlier_max``.

    The IQR fences use ``1.5 * IQR``. Missing observations are ignored by the
    summary statistics. Without ``dates`` only the
    ``Daily`` entries can be computed; calendar resampling needs aligned
    dates.

    Args:
        returns: 1D array-like of simple period returns.
        dates: Optional strictly increasing dates aligned with ``returns``.
        compounded: Compound returns when resampling weekly/monthly/
            quarterly/yearly periods.

    Returns:
        A flat dictionary of Python floats.  Empty samples contribute NaNs
        (and a zero count).
    """
    values = _as_values(returns, name="returns")
    samples: dict[str, FloatArray] = {"Daily": values}
    if dates is not None:
        dates_array = as_datetime64_ns(dates, n_obs=values.size, allow_empty=True)
        samples["Weekly"] = _weekly_values(values, dates_array, compounded=compounded)
        for label, frequency in (
            ("Monthly", _MONTH_PERIOD),
            ("Quarterly", _QUARTER_PERIOD),
            ("Yearly", _YEAR_PERIOD),
        ):
            samples[label] = grouped_returns(
                values,
                dates_array,
                frequency,
                compounded=compounded,
                nan_policy="propagate" if compounded else "skip",
            ).values
    result: dict[str, float] = {}
    for label, sample in samples.items():
        result.update(_period_summary(label, sample))
    return result


def compare_table(
    returns: object,
    benchmark: object,
    *,
    aggregate: str | None = None,
    compounded: bool = True,
    round_vals: int | None = None,
    dates: object | None = None,
) -> tuple[list[str], FloatArray, FloatArray]:
    """Build the comparison table.

    Values are multiplied by 100 and returned as percentages. When
    ``aggregate`` is a calendar period, rows are grouped by component: month of
    year (1-12), quarter of year (1-4), ISO week number, or calendar year.

    Args:
        returns: 1D array-like of strategy simple period returns.
        benchmark: 1D array-like of benchmark simple period returns, with the
            same length as ``returns``.
        aggregate: ``None``/``"D"`` for raw observations, or a string
            containing ``"week"``, ``"month"``, ``"quarter"``, or ``"year"``
            (the short forms ``"W"``, ``"M"``, ``"Q"``, ``"Y"``/``"A"`` are
            also accepted).
        compounded: Compound returns within each aggregate group.
        round_vals: Optional number of decimal places to round the percentage
            values to.
        dates: Strictly increasing dates aligned with the inputs.  Required
            when ``aggregate`` selects a calendar period; used as row labels
            for raw observations.

    Returns:
        ``(labels, strategy_values, benchmark_values)`` where both value
        arrays are percentages with one entry per row.

    Raises:
        ValueError: If the inputs have different lengths, ``aggregate`` is
            unsupported, or calendar aggregation is requested without dates.
    """
    strategy = _as_values(returns, name="returns")
    benchmark_values = _as_values(benchmark, name="benchmark")
    if strategy.size != benchmark_values.size:
        msg = (
            "returns and benchmark must have the same length, got "
            f"{strategy.size} and {benchmark_values.size}"
        )
        raise ValueError(msg)
    period = _normalize_aggregate(aggregate)
    if period == _DAY_PERIOD:
        labels = _day_labels(dates, strategy.size)
        strategy_values = strategy
        benchmark_output = benchmark_values
    else:
        if dates is None:
            msg = f"dates are required for aggregate={aggregate!r}"
            raise ValueError(msg)
        dates_array = as_datetime64_ns(dates, n_obs=strategy.size, allow_empty=True)
        codes = _component_codes(dates_array, period)
        labels, strategy_values = _aggregate_components(strategy, codes, compounded)
        _, benchmark_output = _aggregate_components(
            benchmark_values,
            codes,
            compounded,
        )
    strategy_values = np.ascontiguousarray(strategy_values * _PERCENT, dtype=np.float64)
    benchmark_output = np.ascontiguousarray(
        benchmark_output * _PERCENT,
        dtype=np.float64,
    )
    if round_vals is not None:
        strategy_values = np.round(strategy_values, round_vals)
        benchmark_output = np.round(benchmark_output, round_vals)
    return labels, strategy_values, benchmark_output


def _as_values(values: object, *, name: str) -> FloatArray:
    """Validate a possibly empty, possibly all-missing value array."""
    return as_float64_1d(
        values,
        name=name,
        allow_empty=True,
        allow_all_nan=True,
    )


def _period_summary(label: str, sample: FloatArray) -> dict[str, float]:
    """Return the flat summary entries for one distribution period."""
    observed = sample[~np.isnan(sample)]
    if observed.size == 0:
        return {
            f"{label}_{key}": float("nan")
            for key in (
                "mean",
                "std",
                "min",
                "q05",
                "q25",
                "median",
                "q75",
                "q95",
                "max",
                "lower_fence",
                "upper_fence",
                "outlier_min",
                "outlier_max",
            )
        } | {f"{label}_count": 0.0, f"{label}_outlier_count": 0.0}
    q05, q25, median, q75, q95 = np.quantile(observed, [value / 100.0 for value in _QUANTILES])
    iqr = q75 - q25
    lower_fence = q25 - (_IQR_MULTIPLIER * iqr)
    upper_fence = q75 + (_IQR_MULTIPLIER * iqr)
    outliers = observed[(observed < lower_fence) | (observed > upper_fence)]
    return {
        f"{label}_count": float(observed.size),
        f"{label}_mean": float(np.mean(observed)),
        f"{label}_std": _sample_std(observed),
        f"{label}_min": float(np.min(observed)),
        f"{label}_q05": float(q05),
        f"{label}_q25": float(q25),
        f"{label}_median": float(median),
        f"{label}_q75": float(q75),
        f"{label}_q95": float(q95),
        f"{label}_max": float(np.max(observed)),
        f"{label}_lower_fence": float(lower_fence),
        f"{label}_upper_fence": float(upper_fence),
        f"{label}_outlier_count": float(outliers.size),
        f"{label}_outlier_min": float(np.min(outliers)) if outliers.size else float("nan"),
        f"{label}_outlier_max": float(np.max(outliers)) if outliers.size else float("nan"),
    }


def _sample_std(values: FloatArray) -> float:
    """Return the sample standard deviation, or NaN for fewer than two values."""
    if values.size < _STD_MIN_OBSERVATIONS:
        return float("nan")
    return float(np.std(values, ddof=1))


def _weekly_values(
    values: FloatArray,
    dates: DateArray,
    *,
    compounded: bool,
) -> FloatArray:
    """Aggregate values into weeks ending Monday."""
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    starts, _ = group_bounds(_monday_week_codes(dates))
    return _reduce_groups(values, starts, compounded)


def _monday_week_codes(dates: DateArray) -> IntArray:
    """Return codes that increase at each week ending Monday."""
    days = dates.astype("datetime64[D]").astype(np.int64)
    weekday = (days + _MONDAY_OFFSET) % _DAYS_PER_WEEK
    return (days + ((_DAYS_PER_WEEK - weekday) % _DAYS_PER_WEEK)).astype(np.int64)


def _reduce_groups(
    values: FloatArray,
    starts: IntArray,
    compounded: bool,
) -> FloatArray:
    """Compound or sum contiguous value groups.

    Compounding propagates NaN within a group. Summation skips NaN.
    """
    if compounded:
        growth = 1.0 + values
        return np.multiply.reduceat(growth, starts) - 1.0
    return np.add.reduceat(np.nan_to_num(values, nan=0.0), starts)


def _normalize_aggregate(aggregate: str | None) -> Aggregate:
    """Map an aggregation string to a supported period."""
    if aggregate is None:
        return _DAY_PERIOD
    text = aggregate.lower()
    if "day" in text or text in {"d", "1d"}:
        return _DAY_PERIOD
    if "week" in text or text in {"w", "eow"}:
        return _WEEK_PERIOD
    if "month" in text or text in {"m", "me", "eom"}:
        return _MONTH_PERIOD
    if "quarter" in text or text in {"q", "qe", "eoq"}:
        return _QUARTER_PERIOD
    if "year" in text or text in {"y", "a", "ye", "eoy", "yoy"}:
        return _YEAR_PERIOD
    msg = f"unsupported aggregate {aggregate!r}"
    raise ValueError(msg)


def _component_codes(dates: DateArray, period: Aggregate) -> IntArray:
    """Return the component code for each date."""
    if period == _MONTH_PERIOD:
        return (month_codes(dates) % 12) + 1
    if period == _QUARTER_PERIOD:
        return (quarter_codes(dates) % 4) + 1
    if period == _YEAR_PERIOD:
        return year_codes(dates)
    return _iso_week_numbers(dates)


def _iso_week_numbers(dates: DateArray) -> IntArray:
    """Return ISO week numbers (1-53) for the given dates."""
    days = dates.astype("datetime64[D]").astype(np.int64)
    iso_weekday = ((days + _MONDAY_OFFSET) % _DAYS_PER_WEEK) + 1
    thursdays = dates.astype("datetime64[D]") + (4 - iso_weekday).astype("timedelta64[D]")
    thursday_days = thursdays.astype(np.int64)
    year_start = thursdays.astype("datetime64[Y]").astype("datetime64[D]").astype(np.int64)
    jan_4 = year_start + _JAN_4_OFFSET
    return ((thursday_days - jan_4) // _DAYS_PER_WEEK) + 1


def _aggregate_components(
    values: FloatArray,
    codes: IntArray,
    compounded: bool,
) -> tuple[list[str], FloatArray]:
    """Aggregate values by component code, returning labels and values."""
    if values.size == 0:
        return [], np.empty(0, dtype=np.float64)
    order = np.argsort(codes, kind="stable")
    ordered_codes = codes[order]
    starts, _ = group_bounds(ordered_codes)
    aggregated = _reduce_groups(values[order], starts, compounded)
    labels = [str(int(code)) for code in ordered_codes[starts]]
    return labels, aggregated


def _day_labels(dates: object | None, size: int) -> list[str]:
    """Return raw-observation row labels."""
    if dates is None:
        return [str(index) for index in range(size)]
    dates_array = as_datetime64_ns(dates, n_obs=size, allow_empty=True)
    return [str(date) for date in dates_array.astype("datetime64[D]")]
