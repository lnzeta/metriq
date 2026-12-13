"""Calendar-period aggregation and lookback returns.

Grouped returns skip missing observations by default, matching pandas
reductions: a missing return contributes neither growth nor loss.  Callers that
need gaps to poison a period can request ``nan_policy="propagate"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from metriq.core.dates import (
    Frequency,
    frequency_codes,
    last_observation_indices,
    month_codes,
    period_end,
    quarter_codes,
    shift_months,
    year_codes,
)
from metriq.core.returns import as_lenient_values, prepare_returns, to_prices
from metriq.core.types import (
    DateArray,
    FloatArray,
    IntArray,
    as_datetime64_ns,
    as_float64_1d,
)

type NanPolicy = Literal["skip", "propagate"]
type LookbackMode = Literal["calendar", "rows"]
type PeriodToDateFallback = Literal["first", "nan"]
type ResampleFrequency = Literal["day", "month", "year"]

_SATURDAY = 5
_SUNDAY = 6

MONTH_LABELS: tuple[str, ...] = (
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
)


def _as_values(values: object) -> FloatArray:
    """Validate a possibly empty, possibly all-missing values array."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def _as_nan_policy(policy: str) -> NanPolicy:
    """Validate a period NaN policy."""
    if policy not in {"skip", "propagate"}:
        msg = f"nan_policy must be 'skip' or 'propagate', got {policy!r}"
        raise ValueError(msg)
    return "skip" if policy == "skip" else "propagate"


def _empty_period_series() -> PeriodSeries:
    """Return an empty period series."""
    return PeriodSeries(
        values=np.empty(0, dtype=np.float64),
        dates=np.empty(0, dtype="datetime64[ns]"),
        codes=np.empty(0, dtype=np.int64),
    )


def group_bounds(codes: IntArray) -> tuple[IntArray, IntArray]:
    """Return start and end indices of consecutive equal-code runs.

    Args:
        codes: Non-decreasing integer period codes.

    Returns:
        ``(starts, ends)`` arrays of inclusive group boundaries.
    """
    if codes.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    starts = np.concatenate(
        (np.array([0], dtype=np.int64), np.flatnonzero(codes[1:] != codes[:-1]) + 1)
    )
    ends = np.concatenate((starts[1:] - 1, np.array([codes.size - 1], dtype=np.int64)))
    return starts, ends


@dataclass(frozen=True, slots=True, eq=False)
class PeriodSeries:
    """Values sampled at period boundaries, plus their dates and codes."""

    values: FloatArray
    dates: DateArray
    codes: IntArray


@dataclass(frozen=True, slots=True, eq=False)
class ResampledSeries:
    """Values sampled at calendar boundaries with period-end labels.

    ``labels`` includes every boundary between the first and last input
    period, so a period with no observation carries NaN instead of being
    skipped.  This is the numpy equivalent of ``Series.resample(...).last()``.
    """

    data: FloatArray
    labels: DateArray
    freq: ResampleFrequency


@dataclass(frozen=True, slots=True, eq=False)
class ReturnTable:
    """Monthly return matrix (years by calendar months) with YTD totals."""

    years: IntArray
    months: FloatArray
    ytd: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class LookbackReturns:
    """Trailing returns keyed by lookback length in months."""

    labels: tuple[str, ...]
    months: tuple[int, ...]
    values: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class RollingReturns:
    """Rolling period returns sampled at period ends."""

    dates: DateArray
    values: FloatArray


def last_observation(values: object, dates: object, freq: Frequency = "month") -> PeriodSeries:
    """Take the last observation of each calendar period.

    Args:
        values: Values aligned with ``dates``.
        dates: Strictly increasing dates.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.

    Returns:
        A period-end series carrying values, dates, and period codes.
    """
    array = _as_values(values)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if array.size == 0:
        return _empty_period_series()
    indices = last_observation_indices(dates_array, freq)
    return PeriodSeries(
        values=array[indices],
        dates=dates_array[indices],
        codes=frequency_codes(dates_array, freq)[indices],
    )


def period_price_endpoints(
    prices: object,
    dates: object,
    freq: Frequency = "month",
) -> PeriodSeries:
    """Take the last observed price of each calendar period.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.

    Returns:
        A period-end price series.
    """
    return last_observation(prices, dates, freq)


def monthly_price_endpoints(prices: object, dates: object) -> PeriodSeries:
    """Take the last observed price of each calendar month.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.

    Returns:
        A month-end price series.
    """
    return period_price_endpoints(prices, dates, "month")


def yearly_price_endpoints(prices: object, dates: object) -> PeriodSeries:
    """Take the last observed price of each calendar year.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.

    Returns:
        A year-end price series.
    """
    return period_price_endpoints(prices, dates, "year")


def _last_valid_per_group(values: FloatArray, starts: IntArray) -> FloatArray:
    """Return the last non-NaN value of each contiguous group."""
    positions = np.where(np.isnan(values), -1, np.arange(values.size, dtype=np.int64))
    last = np.maximum.reduceat(positions, starts)
    result = np.full(starts.size, np.nan, dtype=np.float64)
    observed = last >= 0
    result[observed] = values[last[observed]]
    return result


def _month_end_labels(codes: IntArray) -> DateArray:
    """Return month-end labels for ``year * 12 + month - 1`` codes."""
    months = codes - 1970 * 12
    next_starts = (months + 1).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    return (next_starts - 1).astype("datetime64[D]").astype("datetime64[ns]")


def _year_end_labels(codes: IntArray) -> DateArray:
    """Return year-end labels for calendar years."""
    years = codes - 1970
    next_starts = (years + 1).astype("datetime64[Y]").astype("datetime64[D]").astype(np.int64)
    return (next_starts - 1).astype("datetime64[D]").astype("datetime64[ns]")


def resampled_last(
    values: object,
    dates: object,
    freq: ResampleFrequency = "day",
) -> ResampledSeries:
    """Take the last observed value of each calendar period with end labels.

    Every boundary between the first and last observed period is included, so
    periods without an observation carry NaN.  The result mirrors pandas'
    ``resample(...).last()`` label semantics for day, month, and year ends.

    Args:
        values: Values aligned with ``dates``.
        dates: Strictly increasing dates.
        freq: ``"day"``, ``"month"``, or ``"year"``.

    Returns:
        A :class:`ResampledSeries` with period-end labels.

    Raises:
        ValueError: If ``freq`` is unsupported.
    """
    array = _as_values(values)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if freq not in ("day", "month", "year"):
        msg = f"freq must be 'day', 'month', or 'year', got {freq!r}"
        raise ValueError(msg)
    if array.size == 0:
        return ResampledSeries(
            data=np.empty(0, dtype=np.float64),
            labels=np.empty(0, dtype="datetime64[ns]"),
            freq=freq,
        )
    if freq == "day":
        codes = dates_array.astype("datetime64[D]").astype(np.int64)
        labels = np.arange(codes[0], codes[-1] + 1, dtype=np.int64)
        labels_ns = labels.astype("datetime64[D]").astype("datetime64[ns]")
    else:
        codes = month_codes(dates_array) if freq == "month" else year_codes(dates_array)
        labels = np.arange(codes[0], codes[-1] + 1, dtype=np.int64)
        labels_ns = _month_end_labels(labels) if freq == "month" else _year_end_labels(labels)
    starts, _ = group_bounds(codes)
    grouped = _last_valid_per_group(array, starts)
    result = np.full(labels.size, np.nan, dtype=np.float64)
    result[codes[starts] - labels[0]] = grouped
    return ResampledSeries(data=result, labels=labels_ns, freq=freq)


def _aggregate(
    returns: FloatArray,
    starts: IntArray,
    *,
    compounded: bool,
    propagate: bool,
) -> FloatArray:
    """Aggregate contiguous return groups with reduceat.

    In skip mode a group with no observed (non-NaN) returns is NaN, not a
    phantom flat 0.0 period.
    """
    if compounded:
        growth = 1.0 + returns
        if propagate:
            return np.multiply.reduceat(growth, starts) - 1.0
        filled = np.where(np.isnan(growth), 1.0, growth)
        result = np.multiply.reduceat(filled, starts) - 1.0
    elif propagate:
        return np.add.reduceat(returns, starts)
    else:
        result = np.add.reduceat(np.nan_to_num(returns, nan=0.0), starts)
    counts = np.add.reduceat((~np.isnan(returns)).astype(np.int64), starts)
    result[counts == 0] = np.nan
    return result


def grouped_returns(
    returns: object,
    dates: object,
    freq: Frequency = "month",
    *,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
    drop_first: bool = False,
) -> PeriodSeries:
    """Aggregate returns into calendar periods.

    Args:
        returns: Per-period simple returns aligned with ``dates``.
        dates: Strictly increasing dates.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.
        compounded: Compound returns within a period; otherwise sum them.
        nan_policy: ``"skip"`` ignores missing observations; ``"propagate"``
            makes any period containing a missing observation NaN.
        drop_first: Mark the first period missing. The first partial period
            has no prior period-end price.

    Returns:
        A period series sampled at each period's last observation date.

    Raises:
        ValueError: If ``nan_policy`` is unsupported.
    """
    array = as_float64_1d(returns, name="returns", allow_empty=True, allow_all_nan=True)
    policy = _as_nan_policy(nan_policy)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if array.size == 0:
        return _empty_period_series()
    codes = frequency_codes(dates_array, freq)
    starts, ends = group_bounds(codes)
    values = _aggregate(array, starts, compounded=compounded, propagate=policy == "propagate")
    if drop_first:
        values[0] = np.nan
    return PeriodSeries(values=values, dates=dates_array[ends], codes=codes[ends])


def component_returns(
    returns: object,
    dates: object,
    *,
    component: Literal["month", "quarter", "year"] = "month",
    compounded: bool = True,
) -> FloatArray:
    """Aggregate returns by calendar component across years.

    Unlike :func:`grouped_returns`, which groups by a unique calendar period,
    this helper groups by month-of-year (0-11), quarter-of-year (0-3), or
    calendar year. It implements the month/quarter aggregation used by
    win-rate statistics.

    Args:
        returns: Per-period simple returns.
        dates: Strictly increasing dates.
        component: ``"month"``, ``"quarter"``, or ``"year"``.
        compounded: Compound returns within each component; otherwise sum.

    Returns:
        Aggregated values ordered by ascending component.

    Raises:
        ValueError: If ``component`` is unsupported.
    """
    array = _as_values(returns)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if array.size == 0:
        return np.empty(0, dtype=np.float64)
    if component == "month":
        codes = month_codes(dates_array) % 12
    elif component == "quarter":
        codes = quarter_codes(dates_array) % 4
    elif component == "year":
        codes = year_codes(dates_array)
    else:
        msg = f"component must be 'month', 'quarter', or 'year', got {component!r}"
        raise ValueError(msg)
    order = np.argsort(codes, kind="stable")
    starts, _ = group_bounds(codes[order])
    return _aggregate(
        array[order],
        starts,
        compounded=compounded,
        propagate=False,
    )


def monthly_returns(
    returns: object,
    dates: object,
    *,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
    drop_first: bool = False,
) -> PeriodSeries:
    """Aggregate returns into calendar months.

    Args:
        returns: Per-period simple returns.
        dates: Strictly increasing dates.
        compounded: Compound within a month; otherwise sum.
        nan_policy: ``"skip"`` or ``"propagate"``.
        drop_first: Mark the first partial month missing.

    Returns:
        A monthly period series.
    """
    return grouped_returns(
        returns,
        dates,
        "month",
        compounded=compounded,
        nan_policy=nan_policy,
        drop_first=drop_first,
    )


def yearly_returns(
    returns: object,
    dates: object,
    *,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
    drop_first: bool = False,
) -> PeriodSeries:
    """Aggregate returns into calendar years.

    Args:
        returns: Per-period simple returns.
        dates: Strictly increasing dates.
        compounded: Compound within a year; otherwise sum.
        nan_policy: ``"skip"`` or ``"propagate"``.
        drop_first: Mark the first partial year missing.

    Returns:
        A yearly period series.
    """
    return grouped_returns(
        returns,
        dates,
        "year",
        compounded=compounded,
        nan_policy=nan_policy,
        drop_first=drop_first,
    )


def return_table(
    returns: object,
    dates: object,
    *,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
) -> ReturnTable:
    """Build a year-by-month return table with YTD totals.

    Months without an observation are zero. YTD compounds the row (or sums
    it when ``compounded=False``).

    Args:
        returns: Per-period simple returns.
        dates: Strictly increasing dates.
        compounded: Compound within periods and across the YTD row.
        nan_policy: ``"skip"`` or ``"propagate"`` for within-period aggregation.

    Returns:
        A :class:`ReturnTable` with sorted years, a 12-column month matrix, and
        one YTD value per year.
    """
    monthly = monthly_returns(returns, dates, compounded=compounded, nan_policy=nan_policy)
    return return_table_from_monthly_returns(monthly.values, monthly.dates, compounded=compounded)


def return_table_from_monthly_returns(
    returns: object,
    dates: object,
    *,
    compounded: bool = True,
) -> ReturnTable:
    """Assemble a year-by-month return table from already-monthly returns.

    Missing return values leave a zero in the table, matching the adapter's
    container convention.  YTD compounds (or sums) the full twelve-month row.

    Args:
        returns: Monthly simple returns.
        dates: Month-aligned dates.
        compounded: Compound across the YTD row; otherwise sum.

    Returns:
        A :class:`ReturnTable` with sorted years and a 12-column month matrix.
    """
    values = as_float64_1d(
        returns,
        name="returns",
        allow_empty=True,
        allow_all_nan=True,
        allow_infinity=True,
    )
    dates_array = as_datetime64_ns(dates, n_obs=values.size, allow_empty=True)
    if dates_array.size:
        years = np.unique(year_codes(dates_array)).astype(np.int64)
    else:
        years = np.empty(0, dtype=np.int64)
    matrix = np.zeros((years.size, 12), dtype=np.float64)
    if dates_array.size:
        observed = ~np.isnan(values)
        row_positions = np.searchsorted(years, year_codes(dates_array))
        month_positions = dates_array.astype("datetime64[M]").astype(np.int64) % 12
        matrix[row_positions[observed], month_positions[observed]] = values[observed]
    ytd = np.prod(1.0 + matrix, axis=1) - 1.0 if compounded else matrix.sum(axis=1)
    return ReturnTable(years=years, months=matrix, ytd=ytd)


def _last_finite_index(values: FloatArray) -> int:
    """Return the index of the last non-NaN value, or -1."""
    indices = np.flatnonzero(~np.isnan(values))
    return int(indices[-1]) if indices.size else -1


def _lookback_label(months: int) -> str:
    """Return a compact lookback label."""
    if months % 12 == 0:
        return f"{months // 12}y"
    return f"{months}m"


def _last_business_day_of_month(date: DateArray) -> DateArray:
    """Return the last Monday-Friday day of the date's calendar month."""
    month_end = period_end([date], "month")
    days = month_end.astype("datetime64[D]").astype(np.int64)
    weekday = (days + 3) % 7
    adjustment = np.where(weekday == _SATURDAY, 1, np.where(weekday == _SUNDAY, 2, 0))
    return (days - adjustment).astype("datetime64[D]").astype("datetime64[ns]")


def _lookback_value_calendar(
    prices: FloatArray,
    dates: DateArray,
    months: int,
    *,
    last_index: int,
) -> float:
    """Return a calendar lookback return.

    When the final observation is on (or after) the last business day of its
    month, the anchor is the last observation in the month ``months`` earlier.
    Otherwise the anchor is the last observation on or before the same
    day-of-month ``months`` earlier.
    """
    end = dates[last_index]
    business_month_end = _last_business_day_of_month(end)
    if end.astype("datetime64[D]") >= business_month_end.astype("datetime64[D]"):
        codes = month_codes(dates)
        anchor_code = int(codes[last_index]) - months
        candidates = np.flatnonzero((codes <= anchor_code) & ~np.isnan(prices))
    else:
        target = shift_months([end], -months)[0]
        candidates = np.flatnonzero((dates <= target) & ~np.isnan(prices))
    if candidates.size == 0:
        return float("nan")
    denominator = float(prices[candidates[-1]])
    return float(prices[last_index] / denominator - 1.0)


def _lookback_value_rows(
    prices: FloatArray,
    months: int,
    *,
    last_index: int,
    annualization: float,
) -> float:
    """Return a row-count lookback return."""
    rows = round(months * annualization / 12.0)
    index = last_index - rows
    if rows < 1 or index < 0:
        return float("nan")
    denominator = float(prices[index])
    return float(prices[last_index] / denominator - 1.0)


def lookback_returns(
    prices: object,
    dates: object,
    *,
    months: tuple[int, ...] = (1, 3, 6, 12),
    mode: LookbackMode = "calendar",
    annualization: float = 252.0,
) -> LookbackReturns:
    """Calculate trailing returns with calendar or row-count lookbacks.

    Calendar mode anchors on the month ``months`` earlier than the last
    observed price and uses the last observation in or before that month.
    Row-count mode counts observations, using ``round(months * annualization /
    12)`` rows back.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        months: Positive lookback lengths in months.
        mode: ``"calendar"`` or ``"rows"``.
        annualization: Observations per year for row-count mode.

    Returns:
        A :class:`LookbackReturns` bundle.

    Raises:
        ValueError: If ``months`` is empty or not positive, or ``mode`` is
            unsupported.
    """
    array = _as_values(prices)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if mode not in {"calendar", "rows"}:
        msg = f"mode must be 'calendar' or 'rows', got {mode!r}"
        raise ValueError(msg)
    if not months or any(value < 1 for value in months):
        msg = "months must contain positive integers"
        raise ValueError(msg)
    values = np.full(len(months), np.nan, dtype=np.float64)
    last_index = _last_finite_index(array)
    if last_index >= 0:
        for position, length in enumerate(months):
            if mode == "calendar":
                values[position] = _lookback_value_calendar(
                    array, dates_array, length, last_index=last_index
                )
            else:
                values[position] = _lookback_value_rows(
                    array, length, last_index=last_index, annualization=annualization
                )
    return LookbackReturns(
        labels=tuple(_lookback_label(length) for length in months),
        months=tuple(months),
        values=values,
    )


def lookback_return(
    prices: object,
    dates: object,
    months: int,
    *,
    mode: LookbackMode = "calendar",
    annualization: float = 252.0,
) -> float:
    """Return one trailing price return.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        months: Positive lookback length in months.
        mode: ``"calendar"`` or ``"rows"``.
        annualization: Observations per year for row-count mode.

    Returns:
        The trailing return, or NaN when the lookback has no anchor.

    Raises:
        ValueError: If ``months`` is not positive or ``mode`` is unsupported.
    """
    if months < 1:
        msg = f"months must be positive, got {months}"
        raise ValueError(msg)
    return float(
        lookback_returns(
            prices,
            dates,
            months=(months,),
            mode=mode,
            annualization=annualization,
        ).values[0]
    )


def period_to_date_return(
    prices: object,
    dates: object,
    freq: Frequency = "month",
    *,
    fallback: PeriodToDateFallback = "first",
) -> float:
    """Return the current-period-to-date return.

    The denominator is the last observation of the immediately preceding
    calendar period.  When that period has no observation, ``fallback="first"``
    uses the first observation of the current period (if it has more than one)
    or, for a sample confined to a single period, the first observation.  With
    ``fallback="nan"`` a missing prior period yields NaN.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        freq: A calendar frequency (``"week"``, ``"month"``, ``"quarter"``, or
            ``"year"``).
        fallback: ``"first"`` or ``"nan"`` for a missing prior period.

    Returns:
        The return since the prior period's final observation (or the
        documented fallback), or NaN when it cannot be defined.

    Raises:
        ValueError: If ``fallback`` is unsupported.
    """
    if fallback not in {"first", "nan"}:
        msg = f"fallback must be 'first' or 'nan', got {fallback!r}"
        raise ValueError(msg)
    array = _as_values(prices)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    last_index = _last_finite_index(array)
    if last_index < 0:
        return float("nan")
    codes = frequency_codes(dates_array, freq)
    current_code = int(codes[last_index])
    prior = np.flatnonzero((codes == current_code - 1) & ~np.isnan(array))
    if prior.size:
        denominator = float(array[prior[-1]])
    else:
        current = np.flatnonzero((codes == current_code) & ~np.isnan(array))
        single_period = np.unique(codes).size == 1
        if fallback == "nan" or (not single_period and current.size <= 1):
            return float("nan")
        denominator = float(array[current[0]])
    return float(array[last_index] / denominator - 1.0)


def rolling_period_returns(
    prices: object,
    dates: object,
    *,
    window: int = 12,
    freq: Frequency = "month",
) -> RollingReturns:
    """Calculate rolling price-endpoint returns over a window of periods.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        window: Window length in periods.
        freq: Period frequency used for endpoints.

    Returns:
        Rolling returns aligned with the period-end dates; the first ``window``
        entries are NaN.

    Raises:
        ValueError: If ``window`` is not positive.
    """
    if window < 1:
        msg = f"window must be positive, got {window}"
        raise ValueError(msg)
    endpoints = period_price_endpoints(prices, dates, freq)
    values = np.full(endpoints.values.size, np.nan, dtype=np.float64)
    if endpoints.values.size > window:
        values[window:] = endpoints.values[window:] / endpoints.values[:-window] - 1.0
    return RollingReturns(dates=endpoints.dates, values=values)


def rolling_12m_returns(prices: object, dates: object) -> RollingReturns:
    """Calculate rolling twelve-month returns from monthly endpoints.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.

    Returns:
        Rolling twelve-month returns at each month end.
    """
    return rolling_period_returns(prices, dates, window=12, freq="month")


def rolling_resampled_returns(
    prices: object,
    dates: object,
    *,
    window: int = 12,
    freq: ResampleFrequency = "month",
) -> RollingReturns:
    """Calculate rolling returns over every resampled period bin.

    Unlike :func:`rolling_period_returns`, empty calendar bins between
    observations are retained, so a ``window`` of twelve compares the same
    calendar month one year earlier even for sparse inputs.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        window: Window length in periods.
        freq: Resample frequency.

    Returns:
        Rolling returns aligned with period-end labels.

    Raises:
        ValueError: If ``window`` is not positive.
    """
    if window < 1:
        msg = f"window must be positive, got {window}"
        raise ValueError(msg)
    endpoints = resampled_last(prices, dates, freq)
    values = np.full(endpoints.data.size, np.nan, dtype=np.float64)
    if endpoints.data.size > window:
        values[window:] = endpoints.data[window:] / endpoints.data[:-window] - 1.0
    return RollingReturns(dates=endpoints.labels, values=values)


@dataclass(frozen=True, slots=True, eq=False)
class AlignedReturns:
    """A strategy return series aligned with an optional benchmark.

    ``values`` and ``dates`` describe the strategy sample after optional NaN
    removal and common-start alignment.  ``benchmark`` holds benchmark returns
    reindexed onto exactly the strategy dates (NaN where the benchmark has no
    observation); it is ``None`` when no benchmark was supplied.
    """

    values: FloatArray
    dates: DateArray
    benchmark: FloatArray | None = None


def _first_nonzero(values: FloatArray) -> int:
    """Return the first index whose value is not zero (NaN counts as nonzero)."""
    positions = np.flatnonzero(values != 0)
    return int(positions[0]) if positions.size else 0


def _same_members(left: DateArray, right: DateArray) -> bool:
    """Return whether two date arrays cover the same unique dates."""
    return bool(np.array_equal(np.unique(left.astype(np.int64)), np.unique(right.astype(np.int64))))


def _reindex_exact(values: FloatArray, dates: DateArray, target: DateArray) -> FloatArray:
    """Reindex values onto exact target dates, leaving missing entries NaN."""
    result = np.full(target.size, np.nan, dtype=np.float64)
    if dates.size == 0 or target.size == 0:
        return result
    positions = np.searchsorted(dates.astype(np.int64), target.astype(np.int64))
    clipped = np.clip(positions, 0, dates.size - 1)
    valid = (positions < dates.size) & (dates[clipped] == target)
    result[valid] = values[clipped[valid]]
    return result


def _realign_benchmark(
    values: FloatArray,
    dates: DateArray,
    period: DateArray,
) -> tuple[FloatArray, DateArray]:
    """Rebuild a benchmark onto the strategy period with daily backfilling."""
    if period.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype="datetime64[ns]")
    prices = to_prices(values, start=1.0, nan_policy="zero")
    first_day = int(period[0].astype("datetime64[D]").astype(np.int64))
    last_day = int(period[-1].astype("datetime64[D]").astype(np.int64))
    daily = np.arange(first_day, last_day + 1, dtype=np.int64).astype("datetime64[D]")
    daily_ns = daily.astype("datetime64[ns]")
    benchmark_ns = dates.astype(np.int64)
    positions = np.searchsorted(benchmark_ns, daily_ns.astype(np.int64), side="left")
    clipped = np.clip(positions, 0, max(dates.size - 1, 0))
    daily_values = np.full(daily_ns.size, np.nan, dtype=np.float64)
    if dates.size:
        valid = positions < dates.size
        daily_values[valid] = prices[clipped[valid]]
    target_ns = period.astype(np.int64)
    target_positions = np.searchsorted(daily_ns.astype(np.int64), target_ns, side="left")
    target_clipped = np.clip(target_positions, 0, daily_ns.size - 1)
    exact = (target_positions < daily_ns.size) & (
        daily_ns[target_clipped].astype(np.int64) == target_ns
    )
    selected = np.full(period.size, np.nan, dtype=np.float64)
    selected[exact] = daily_values[target_clipped[exact]]
    changed = np.full(period.size, np.nan, dtype=np.float64)
    if period.size > 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            changed[1:] = selected[1:] / selected[:-1] - 1.0
    changed[np.isinf(changed)] = np.nan
    changed[np.isnan(changed)] = 0.0
    return changed, period


def prepare_benchmark_returns(
    benchmark: object,
    benchmark_dates: object,
    period: object,
    *,
    from_returns: bool = False,
) -> tuple[FloatArray, DateArray]:
    """Prepare benchmark values against a strategy period.

    When the benchmark and strategy indexes differ, the benchmark is rebuilt
    as a price index, backfilled onto a daily calendar, resampled to the
    strategy dates, converted back to returns, and filled with zero.  Missing
    observations are then dropped and price-like values converted to returns,
    unless ``from_returns`` is set: the values are then already returns and
    are kept as-is (only infinities become NaN).

    Args:
        benchmark: Benchmark prices or returns.
        benchmark_dates: Dates aligned with ``benchmark``.
        period: Strategy dates the benchmark is aligned to.
        from_returns: Treat ``benchmark`` as already-converted returns and
            skip the price-like percentage-change conversion.

    Returns:
        Prepared benchmark returns and their dates.
    """
    values = as_lenient_values(benchmark, name="benchmark")
    dates = as_datetime64_ns(benchmark_dates, n_obs=values.size, allow_empty=True)
    period_array = as_datetime64_ns(period, allow_empty=True)
    if not _same_members(period_array, dates):
        values, dates = _realign_benchmark(values, dates, period_array)
    observed = ~np.isnan(values)
    values = values[observed]
    dates = dates[observed]
    if from_returns:
        values[np.isinf(values)] = np.nan
        return values, dates
    return prepare_returns(values, apply_rf=False), dates


def align_benchmark_returns(
    returns: object,
    dates: object,
    benchmark: object | None = None,
    benchmark_dates: object | None = None,
    *,
    match_dates: bool = True,
    from_returns: bool = False,
) -> AlignedReturns:
    """Align strategy returns and an optional benchmark to a common start.

    NaN strategy observations are dropped when ``match_dates`` is true.  The
    benchmark is prepared against the strategy period and, when matching, both
    series start at the later of their first non-zero observations.  The
    benchmark is returned reindexed onto exactly the strategy dates.

    Args:
        returns: Strategy simple returns.
        dates: Dates aligned with ``returns``.
        benchmark: Optional benchmark returns or prices.
        benchmark_dates: Dates aligned with ``benchmark``.
        match_dates: Drop missing strategy rows and align the common start.
        from_returns: Treat ``benchmark`` as already-converted returns and
            skip the price-like percentage-change conversion.

    Returns:
        An :class:`AlignedReturns` bundle.

    Raises:
        ValueError: If a benchmark is supplied without dates.
    """
    values = as_lenient_values(returns, name="returns")
    dates_array = as_datetime64_ns(dates, n_obs=values.size, allow_empty=True)
    if match_dates:
        observed = ~np.isnan(values)
        values = values[observed]
        dates_array = dates_array[observed]
    if benchmark is None:
        return AlignedReturns(values=values, dates=dates_array)
    if benchmark_dates is None:
        msg = "benchmark dates are required when a benchmark is supplied"
        raise ValueError(msg)
    options, option_dates = prepare_benchmark_returns(
        benchmark, benchmark_dates, dates_array, from_returns=from_returns
    )
    if match_dates:
        if options.size == 0:
            msg = "benchmark has no observations in the strategy period"
            raise ValueError(msg)
        start = max(dates_array[_first_nonzero(values)], option_dates[_first_nonzero(options)])
        strategy_mask = dates_array >= start
        values = values[strategy_mask]
        dates_array = dates_array[strategy_mask]
        benchmark_mask = option_dates >= start
        options = options[benchmark_mask]
        option_dates = option_dates[benchmark_mask]
    aligned = _reindex_exact(options, option_dates, dates_array)
    return AlignedReturns(values=values, dates=dates_array, benchmark=aligned)
