"""Numpy helpers for the annualization-compatible adapter.

The core engine uses annualized scalar risk-free rates and calendar dates.
This adapter accepts per-observation risk-free rates, annualizes by row counts,
and returns percentile tail statistics. These helpers keep that arithmetic out
of the adapter.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from metriq.core.types import DateArray, FloatArray, as_datetime64_ns, as_float64_1d

type Period = Literal["daily", "weekly", "monthly", "quarterly", "yearly"]

_DAILY = 252.0
_WEEKLY = 52.0
_MONTHLY = 12.0
_QUARTERLY = 4.0
_YEARLY = 1.0
_FACTORS = {
    "daily": _DAILY,
    "weekly": _WEEKLY,
    "monthly": _MONTHLY,
    "quarterly": _QUARTERLY,
    "yearly": _YEARLY,
}
_DAYS_PER_YEAR = 365.25
_MIN_OBSERVATIONS = 2
_MIN_ANNUAL_VOL_OBSERVATIONS = 2


def _values(values: object) -> FloatArray:
    """Return a lenient 1D float sample."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def annualization_factor(period: str, annualization: float | None) -> float:
    """Return the annualization factor."""
    if annualization is not None:
        return float(annualization)
    try:
        return _FACTORS[str(period).lower()]
    except KeyError as exc:
        msg = f"unsupported period {period!r}"
        raise ValueError(msg) from exc


def simple_returns(prices: object) -> FloatArray:
    """Return simple returns without the initial baseline row."""
    values = as_float64_1d(prices, name="prices", allow_empty=True)
    result = np.full(values.size, np.nan, dtype=np.float64)
    if values.size > 1:
        result[1:] = values[1:] / values[:-1] - 1.0
    return result[1:]


def cum_returns(returns: object, starting_value: float = 0.0) -> FloatArray:
    """Return the cumulative return path with NaN treated as flat."""
    values = _values(returns)
    factors = np.where(np.isnan(values), 1.0, 1.0 + values)
    path = np.cumprod(factors)
    return path - 1.0 if starting_value == 0.0 else path * starting_value


def cum_returns_final(returns: object, starting_value: float = 0.0) -> float:
    """Return the terminal cumulative return with NaN treated as one."""
    values = _values(returns)
    if values.size == 0:
        return float("nan")
    terminal = float(np.nanprod(1.0 + values))
    return terminal - 1.0 if starting_value == 0.0 else terminal * starting_value


def annual_return(returns: object, annualization: float) -> float:
    """Return the row-count annualized return."""
    values = _values(returns)
    count = values.size
    if count < 1:
        return float("nan")
    terminal = cum_returns_final(values, starting_value=1.0)
    years = float(count) / float(annualization)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return float(terminal ** (1.0 / years) - 1.0)


def annual_volatility(returns: object, annualization: float, alpha: float = 2.0) -> float:
    """Return the annualized volatility with the stability exponent."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size < _MIN_ANNUAL_VOL_OBSERVATIONS:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return float(observed.std(ddof=1) * annualization ** (1.0 / alpha))


def _zero_dispersion_std(values: FloatArray, std: float) -> float:
    """Return zero for a finite standard deviation of a constant sample."""
    observed = values[~np.isnan(values)]
    if observed.size == 0 or not np.isfinite(std):
        return std
    if float(np.nanmax(observed)) == float(np.nanmin(observed)):
        return 0.0
    return std


def sharpe_ratio(returns: object, risk_free: float, annualization: float) -> float:
    """Return the per-period-risk-free Sharpe ratio."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size < _MIN_OBSERVATIONS:
        return float("nan")
    adjusted = observed - risk_free
    std = _zero_dispersion_std(adjusted, float(adjusted.std(ddof=1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.divide(float(adjusted.mean()), std) * np.sqrt(annualization))


def sortino_ratio(returns: object, required_return: float, annualization: float) -> float:
    """Return the Sortino ratio."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size < 1:
        return float("nan")
    adjusted = observed - required_return
    downside = float(np.sqrt(np.mean(np.minimum(adjusted, 0.0) ** 2)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.divide(float(adjusted.mean()), downside) * np.sqrt(annualization))


def max_drawdown(returns: object) -> float:
    """Return the maximum drawdown from a return stream."""
    values = _values(returns)
    if values.size == 0:
        return float("nan")
    factors = np.where(np.isnan(values), 1.0, 1.0 + values)
    path = np.concatenate(([1.0], np.cumprod(factors)))
    peaks = np.maximum.accumulate(path)
    return float(np.min(path / peaks - 1.0))


def calmar_ratio(returns: object, annualization: float) -> float:
    """Return the Calmar ratio, NaN when there is no drawdown."""
    worst = max_drawdown(returns)
    if not np.isfinite(worst) or worst >= 0.0:
        return float("nan")
    return annual_return(returns, annualization) / abs(worst)


def omega_ratio(
    returns: object,
    risk_free: float,
    required_return: float,
    annualization: float,
) -> float:
    """Return the Omega ratio."""
    values = _values(returns)
    if values.size < _MIN_OBSERVATIONS:
        return float("nan")
    if annualization == 1.0:
        threshold = required_return
    elif required_return <= -1.0:
        return float("nan")
    else:
        threshold = (1.0 + required_return) ** (1.0 / annualization) - 1.0
    adjusted = values - risk_free - threshold
    gains = adjusted[adjusted > 0.0]
    loss = -float(adjusted[adjusted < 0.0].sum())
    if loss > 0.0:
        return float(gains.sum()) / loss
    if gains.size > 0 and bool(np.isfinite(gains).all()):
        return float("inf")
    return float("nan")


def value_at_risk(returns: object, cutoff: float = 0.05) -> float:
    """Return the empirical lower-tail percentile."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return float("nan")
    return float(np.percentile(observed, 100.0 * cutoff))


def conditional_value_at_risk(returns: object, cutoff: float = 0.05) -> float:
    """Return the mean of the empirical lower tail."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return float("nan")
    index = int((observed.size - 1) * cutoff)
    return float(np.mean(np.partition(observed, index)[: index + 1]))


def aggregate_returns(
    returns: object,
    dates: object,
    convert_to: str,
) -> tuple[FloatArray, DateArray]:
    """Aggregate returns by ISO week, month, or year.

    Returns:
        Aggregated values and the last observation date of each bin.

    Raises:
        ValueError: If ``convert_to`` is unsupported.
    """
    values = _values(returns)
    dates_array = as_datetime64_ns(dates, n_obs=values.size, allow_empty=True)
    key = str(convert_to).lower()
    if key == "weekly":
        keys = _iso_week_codes(dates_array)
    elif key == "monthly":
        keys = dates_array.astype("datetime64[M]").astype(np.int64)
    elif key == "quarterly":
        keys = dates_array.astype("datetime64[M]").astype(np.int64) // 3
    elif key == "yearly":
        keys = dates_array.astype("datetime64[Y]").astype(np.int64)
    else:
        msg = (
            f"convert_to must be 'weekly', 'monthly', 'quarterly', or 'yearly', got {convert_to!r}"
        )
        raise ValueError(msg)
    if values.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype="datetime64[ns]")
    starts = np.concatenate(([0], np.flatnonzero(keys[1:] != keys[:-1]) + 1))
    ends = np.concatenate((starts[1:] - 1, [values.size - 1]))
    result = np.full(starts.size, np.nan, dtype=np.float64)
    for position, (start, end) in enumerate(zip(starts, ends, strict=True)):
        chunk = values[start : end + 1]
        observed = chunk[~np.isnan(chunk)]
        result[position] = float(np.prod(1.0 + observed) - 1.0) if observed.size else float("nan")
    return result, dates_array[ends]


def _civil_year(days: np.ndarray) -> np.ndarray:
    """Return the calendar year of epoch-day numbers (Hinnant's algorithm)."""
    shifted = days + 719468
    era = np.floor_divide(shifted, 146097)
    day_of_era = shifted - era * 146097
    year_of_era = (
        day_of_era - day_of_era // 1460 + day_of_era // 36524 - day_of_era // 146096
    ) // 365
    year = year_of_era + era * 400
    day_of_year = day_of_era - (365 * year_of_era + year_of_era // 4 - year_of_era // 100)
    month_index = (5 * day_of_year + 2) // 153
    month = np.where(month_index < 10, month_index + 3, month_index - 9)  # noqa: PLR2004
    return np.where(month <= 2, year + 1, year)  # noqa: PLR2004


def _jan1_days(year: np.ndarray) -> np.ndarray:
    """Return epoch-day numbers of January 1 for calendar years."""
    shifted_year = year - 1
    era = np.floor_divide(shifted_year, 400)
    year_of_era = shifted_year - era * 400
    day_of_year = (153 * 10 + 2) // 5
    day_of_era = year_of_era * 365 + year_of_era // 4 - year_of_era // 100 + day_of_year
    return era * 146097 + day_of_era - 719468


def _iso_week_codes(dates: DateArray) -> np.ndarray:
    """Return integer ISO year-week codes for a date array."""
    days = dates.astype("datetime64[D]").astype(np.int64)
    if days.size == 0:
        return np.empty(0, dtype=np.int64)
    weekday = (days + 3) % 7
    thursday = days + (3 - weekday)
    iso_year = _civil_year(thursday)
    week = (thursday - _jan1_days(iso_year)) // 7 + 1
    return iso_year * 100 + week


def drawdown_series(returns: object) -> FloatArray:
    """Return the drawdown series from a return stream."""
    values = _values(returns)
    path = cum_returns(values, starting_value=0.0) + 1.0
    peaks = np.maximum.accumulate(path)
    return path / peaks - 1.0


def rolling_start(window: int) -> int:
    """Return the first output position of a rolling result."""
    if window < 1:
        msg = f"window must be positive, got {window}"
        raise ValueError(msg)
    return window - 1


def aggregate_labels(dates: object, convert_to: str) -> list[object]:
    """Return group labels for aggregated dates."""
    dates_array = as_datetime64_ns(dates, allow_empty=True)
    key = str(convert_to).lower()
    labels: list[object] = []
    for value in dates_array.astype("datetime64[D]"):
        day = value.item()
        if key == "weekly":
            iso = day.isocalendar()
            labels.append((iso[0], iso[1]))
        elif key == "monthly":
            labels.append((day.year, day.month))
        elif key == "quarterly":
            labels.append((day.year, (day.month - 1) // 3 + 1))
        elif key == "yearly":
            labels.append(day.year)
        else:
            msg = (
                "convert_to must be 'weekly', 'monthly', 'quarterly', or "
                f"'yearly', got {convert_to!r}"
            )
            raise ValueError(msg)
    return labels
