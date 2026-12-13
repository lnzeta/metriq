"""Calendar mathematics for the numpy core.

All functions work on normalized ``datetime64[ns]`` arrays (or single
``datetime64`` scalars) and never import pandas.  Month arithmetic uses
zero-based month codes (``year * 12 + month - 1``) so period grouping and
lookbacks are simple integer comparisons.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from metriq.core.types import DateArray, FloatArray, IntArray, as_datetime64_ns

type Frequency = Literal["week", "month", "year", "quarter"]

_SECONDS_PER_YEAR = 365.25 * 86_400.0
_DAYS_PER_WEEK = 7
_WEEKDAYS_PER_WEEK = 5
_MAX_BUSINESS_GAP_DAYS = 3
_QUARTER_MONTHS = 3
_MONDAY_OFFSET = 3
_ISO_THURSDAY = 4
_JAN_4_OFFSET = 3
_ISO_WEEKS_PER_YEAR = 53


def _as_days(dates: DateArray) -> IntArray:
    """Return whole days since the Unix epoch."""
    return dates.astype("datetime64[D]").astype(np.int64)


def _days_to_ns(days: IntArray | npt.NDArray[np.intp]) -> DateArray:
    """Convert whole epoch days to ``datetime64[ns]``."""
    return days.astype("datetime64[D]").astype("datetime64[ns]")


def _month_index(dates: DateArray) -> IntArray:
    """Return months since 1970-01 for each date."""
    return dates.astype("datetime64[M]").astype(np.int64)


def month_codes(dates: object) -> IntArray:
    """Return zero-based calendar month codes (``year * 12 + month - 1``).

    Args:
        dates: ``datetime64`` array-like or integer epoch days.

    Returns:
        An integer array of month codes.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    years = normalized.astype("datetime64[Y]").astype(np.int64) + 1970
    month_of_year = _month_index(normalized) % 12
    return years * 12 + month_of_year


def year_codes(dates: object) -> IntArray:
    """Return calendar years for each date.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.

    Returns:
        An integer array of calendar years.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    return normalized.astype("datetime64[Y]").astype(np.int64) + 1970


def quarter_codes(dates: object) -> IntArray:
    """Return zero-based calendar quarter codes (``year * 4 + quarter - 1``).

    Args:
        dates: ``datetime64`` array-like or integer epoch days.

    Returns:
        An integer array of quarter codes.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    years = normalized.astype("datetime64[Y]").astype(np.int64) + 1970
    quarter_of_year = (_month_index(normalized) % 12) // 3
    return years * 4 + quarter_of_year


def _iso_week_parts(dates: object) -> tuple[IntArray, IntArray]:
    """Return the ISO year and ISO week number for each date."""
    normalized = as_datetime64_ns(dates, allow_empty=True)
    days = _as_days(normalized)
    iso_weekday = ((days + _MONDAY_OFFSET) % _DAYS_PER_WEEK) + 1
    thursday_days = days + (_ISO_THURSDAY - iso_weekday)
    thursday_dates = _days_to_ns(thursday_days)
    iso_years = thursday_dates.astype("datetime64[Y]").astype(np.int64) + 1970
    year_start = thursday_dates.astype("datetime64[Y]").astype("datetime64[D]").astype(np.int64)
    iso_weeks = ((thursday_days - (year_start + _JAN_4_OFFSET)) // _DAYS_PER_WEEK) + 1
    return iso_years, iso_weeks


def week_codes(dates: object) -> IntArray:
    """Return integer ISO week codes.

    Codes combine the ISO year and ISO week number, so they are unique and
    non-decreasing for increasing dates.  Week 1 is the week containing the
    first Thursday of the year (equivalently, containing January 4).

    Args:
        dates: ``datetime64`` array-like or integer epoch days.

    Returns:
        An integer array of ISO week codes.
    """
    iso_years, iso_weeks = _iso_week_parts(dates)
    return iso_years * _ISO_WEEKS_PER_YEAR + iso_weeks


def frequency_codes(dates: object, freq: Frequency) -> IntArray:
    """Return integer period codes for a named frequency.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.

    Returns:
        Integer period codes, non-decreasing for increasing dates.

    Raises:
        ValueError: If ``freq`` is not a supported frequency.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    if freq == "week":
        return week_codes(normalized)
    if freq == "month":
        return month_codes(normalized)
    if freq == "year":
        return year_codes(normalized)
    if freq == "quarter":
        return quarter_codes(normalized)
    msg = f"freq must be 'week', 'month', 'year', or 'quarter', got {freq!r}"
    raise ValueError(msg)


def period_start(dates: object, freq: Frequency) -> DateArray:
    """Return the first calendar day of the containing period.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.

    Returns:
        The period-start date for each input date.

    Raises:
        ValueError: If ``freq`` is not a supported frequency.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    if freq == "week":
        days = _as_days(normalized)
        iso_weekday = ((days + _MONDAY_OFFSET) % _DAYS_PER_WEEK) + 1
        return _days_to_ns(days - (iso_weekday - 1))
    months = _month_index(normalized)
    if freq == "year":
        months = (months // 12) * 12
    elif freq == "quarter":
        months = (months // 3) * 3
    elif freq != "month":
        msg = f"freq must be 'week', 'month', 'year', or 'quarter', got {freq!r}"
        raise ValueError(msg)
    return _days_to_ns(months.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64))


def period_end(dates: object, freq: Frequency) -> DateArray:
    """Return the last calendar day of the containing period.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.

    Returns:
        The period-end date for each input date.

    Raises:
        ValueError: If ``freq`` is not a supported frequency.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    if freq == "week":
        days = _as_days(normalized)
        iso_weekday = ((days + _MONDAY_OFFSET) % _DAYS_PER_WEEK) + 1
        return _days_to_ns(days + (_DAYS_PER_WEEK - iso_weekday))
    months = _month_index(normalized)
    if freq == "year":
        months = (months // 12) * 12 + 12
    elif freq == "quarter":
        months = (months // 3) * 3 + 3
    elif freq == "month":
        months = months + 1
    else:
        msg = f"freq must be 'week', 'month', 'year', or 'quarter', got {freq!r}"
        raise ValueError(msg)
    next_start = months.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    return _days_to_ns(next_start - 1)


def last_observation_indices(dates: object, freq: Frequency) -> IntArray:
    """Return indices of the last observation in each consecutive period.

    Args:
        dates: Strictly increasing ``datetime64`` array-like or epoch days.
        freq: ``"week"``, ``"month"``, ``"year"``, or ``"quarter"``.

    Returns:
        Indices of the last observation of each period, in order.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    if normalized.size == 0:
        return np.empty(0, dtype=np.int64)
    codes = frequency_codes(normalized, freq)
    changes = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    return np.concatenate((changes - 1, np.array([normalized.size - 1], dtype=np.int64)))


def day_differences(dates: object) -> IntArray:
    """Return calendar-day differences between consecutive dates.

    The first difference is zero so the result aligns with the input.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.

    Returns:
        An integer array of day differences, starting at zero.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    days = _as_days(normalized)
    return np.diff(days, prepend=days[:1].astype(np.int64))


def year_fraction(start: object, end: object) -> float:
    """Return the calendar year fraction between two dates.

    Uses a 365.25-day year approximation.

    Args:
        start: Start date as ``datetime64`` or integer epoch days.
        end: End date as ``datetime64`` or integer epoch days.

    Returns:
        ``(end - start)`` in days divided by 365.25.

    Raises:
        ValueError: If ``start`` is after ``end``.
    """
    start_date = as_datetime64_ns([start])[0]  # type: ignore[arg-type]
    end_date = as_datetime64_ns([end])[0]  # type: ignore[arg-type]
    if start_date > end_date:
        msg = "start cannot be later than end"
        raise ValueError(msg)
    seconds = float((end_date - start_date) / np.timedelta64(1, "s"))
    return seconds / _SECONDS_PER_YEAR


def year_fractions(start: object, end: object) -> FloatArray:
    """Vectorized calendar year fraction using the 365.25-day convention.

    Args:
        start: Start dates as a ``datetime64`` array-like or integer epoch days.
        end: End dates with the same length and form as ``start``.

    Returns:
        ``(end - start)`` in days divided by 365.25, element by element.

    Raises:
        ValueError: If the inputs differ in length or any start is after its end.
    """
    start_dates = as_datetime64_ns(start, allow_empty=True, require_increasing=False)
    end_dates = as_datetime64_ns(
        end, n_obs=start_dates.size, allow_empty=True, require_increasing=False
    )
    if np.any(end_dates < start_dates):
        msg = "start cannot be later than end"
        raise ValueError(msg)
    seconds = (end_dates - start_dates) / np.timedelta64(1, "s")
    return seconds.astype(np.float64) / _SECONDS_PER_YEAR


def periods_year_fraction(periods: float, annualization: float) -> float:
    """Return a year fraction from a count of return periods.

    Args:
        periods: Number of observed return periods.
        annualization: Periods per year, e.g. 252 for daily data.

    Returns:
        ``periods / annualization``.

    Raises:
        ValueError: If ``annualization`` is not finite and positive.
    """
    if not np.isfinite(annualization) or annualization <= 0:
        msg = f"annualization must be finite and positive, got {annualization}"
        raise ValueError(msg)
    return float(periods) / float(annualization)


def shift_months(dates: object, months: int) -> DateArray:
    """Shift dates by whole calendar months, clamping the day of month.

    Shifting 2024-01-31 by one month yields 2024-02-29 (not March 2).

    Args:
        dates: ``datetime64`` array-like or integer epoch days.
        months: Number of months to add (may be negative).

    Returns:
        The shifted dates as ``datetime64[ns]``.
    """
    if isinstance(months, bool) or not isinstance(months, (int, np.integer)):
        msg = f"months must be an integer, got {months!r}"
        raise TypeError(msg)
    normalized = as_datetime64_ns(dates, allow_empty=True)
    month_index = _month_index(normalized)
    day_of_month = _as_days(normalized) - _as_days(period_start(normalized, "month"))
    target_month = month_index + int(months)
    target_start = target_month.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    next_start = (target_month + 1).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    target_day = np.minimum(day_of_month, next_start - target_start - 1)
    return _days_to_ns(target_start + target_day)


def dates_in_ns(dates: object) -> DateArray:
    """Public alias returning normalized ``datetime64[ns]`` dates.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.

    Returns:
        A contiguous 1D ``datetime64[ns]`` array.
    """
    return as_datetime64_ns(dates)


def _calendar_alias(dates: DateArray) -> str | None:
    """Return a month-, quarter-, or year-end alias when dates align."""
    month_ends = dates == period_end(dates, "month")
    if bool(month_ends.all()):
        steps = np.diff(month_codes(dates))
        if bool((steps == 1).all()):
            return "ME"
        if bool((steps == _QUARTER_MONTHS).all()):
            return "QE"
    year_ends = dates == period_end(dates, "year")
    if bool(year_ends.all()) and bool((np.diff(year_codes(dates)) == 1).all()):
        return "YE"
    return None


def _fixed_alias(diffs: IntArray) -> str | None:
    """Return a fixed-day/week alias when every spacing is identical."""
    if not bool((diffs == diffs[0]).all()):
        return None
    step = int(diffs[0])
    if step == 1:
        return "D"
    if step % _DAYS_PER_WEEK == 0:
        quotient = step // _DAYS_PER_WEEK
        return "W" if quotient == 1 else f"{quotient}W"
    return f"{step}D"


def _business_alias(days: IntArray, diffs: IntArray) -> str | None:
    """Return ``B`` for a Monday-Friday sequence with small gaps."""
    weekdays = (days + 3) % _DAYS_PER_WEEK
    if (
        bool((weekdays < _WEEKDAYS_PER_WEEK).all())
        and int(diffs.max()) <= _MAX_BUSINESS_GAP_DAYS
        and int(np.median(diffs)) == 1
    ):
        return "B"
    return None


def _infer_frequency_alias(dates: DateArray) -> str | None:
    """Infer a simple pandas-style offset alias from a date sequence.

    Only the aliases relevant to performance statistics are returned: daily,
    business-daily, weekly, month-end, quarter-end, year-end, and ``nD``/``nW``
    multipliers.  Irregular sequences return None, matching pandas' strict
    inference.
    """
    if dates.size < 2:  # noqa: PLR2004
        return None
    days = _as_days(dates)
    diffs = np.diff(days)
    if bool((diffs <= 0).any()):
        return None
    calendar = _calendar_alias(dates)
    if calendar is not None:
        return calendar
    fixed = _fixed_alias(diffs)
    if fixed is not None:
        return fixed
    return _business_alias(days, diffs)


def infer_annualization(dates: object, annualization: float = 252.0) -> float | None:  # noqa: PLR0911
    """Infer periods per year from a date index.

    Infers periods per year from common date frequencies: daily and
    business-daily data annualize with ``annualization``, weekly with 52,
    month-end with 12, quarter-end with 4, and year-end with 1.  Multipliers
    such as ``2D`` divide the base count.

    Args:
        dates: Strictly increasing dates.
        annualization: Base periods per year for daily-or-finer data.

    Returns:
        The inferred periods per year, or None when the frequency is irregular.
    """
    if not np.isfinite(annualization) or annualization <= 0:
        msg = f"annualization must be finite and positive, got {annualization}"
        raise ValueError(msg)
    normalized = as_datetime64_ns(dates, allow_empty=True)
    alias = _infer_frequency_alias(normalized)
    if alias is None:
        return None
    if alias == "D":
        return annualization
    if alias == "B":
        return annualization
    if alias == "W":
        return 52.0
    if alias == "ME":
        return 12.0
    if alias == "QE":
        return 4.0
    if alias == "YE":
        return 1.0
    if alias.endswith("W"):
        return 52.0 / int(alias[:-1])
    return annualization / int(alias[:-1])


def typical_spacing_days(dates: object) -> float:
    """Return the median calendar-day spacing of a date index.

    Business-daily sequences carry a one-day spacing even though their median
    observed gap can be longer.

    Args:
        dates: Dates.

    Returns:
        Median positive spacing in days, or NaN with fewer than two dates.
    """
    normalized = as_datetime64_ns(dates, allow_empty=True)
    if normalized.size < 2:  # noqa: PLR2004
        return float("nan")
    days = _as_days(normalized)
    diffs = np.diff(days)
    spacing = float(np.median(diffs))
    if spacing >= 2 and _infer_frequency_alias(normalized) == "B":  # noqa: PLR2004
        return 1.0
    return spacing
