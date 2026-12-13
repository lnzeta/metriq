"""Scalar performance metrics.

Every metric accepts plain numpy arrays. Convention differences are explicit
keyword arguments; nothing depends on module state. Insufficient or entirely
missing samples yield NaN rather than raising, while the strict bundle and
batch boundaries validate inputs.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Literal

import numpy as np

from metriq.core.dates import Frequency, period_start, shift_months, year_fraction
from metriq.core.drawdown import (
    BaselinePolicy,
    auto_drawdown_series,
    auto_max_drawdown,
    drawdown_series,
    max_drawdown,
)
from metriq.core.periods import grouped_returns, rolling_12m_returns, rolling_resampled_returns
from metriq.core.returns import comp, excess_returns, looks_like_prices, prepare_returns, to_prices
from metriq.core.types import (
    BoolArray,
    DateArray,
    FloatArray,
    Kind,
    as_datetime64_ns,
    as_float64_1d,
    as_kind,
    as_scalar_float,
)

type ZeroRisk = Literal["nan", "inf"]
type CvarMethod = Literal["normal", "historical"]
type CagrBasis = Literal["calendar", "periods"]
type DispersionPolicy = Literal["std", "range"]
type WinRateDenominator = Literal["observed", "all"]
type ZeroLoss = Literal["inf", "zero", "nan"]

_DEFAULT_ANNUALIZATION = 252.0
_FPERR_TOLERANCE = 1e-14
_MIN_OBSERVATIONS = 2
_MIN_SKEW_OBSERVATIONS = 3
_MIN_KURTOSIS_OBSERVATIONS = 4


def _as_values(values: object) -> FloatArray:
    """Validate a possibly empty, possibly all-missing sample."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def _as_zero_risk(policy: str) -> ZeroRisk:
    """Validate a zero-risk-denominator policy."""
    if policy not in {"nan", "inf"}:
        msg = f"zero_risk must be 'nan' or 'inf', got {policy!r}"
        raise ValueError(msg)
    return "nan" if policy == "nan" else "inf"


def _as_cagr_basis(basis: str) -> CagrBasis:
    """Validate a CAGR basis."""
    if basis not in {"calendar", "periods"}:
        msg = f"basis must be 'calendar' or 'periods', got {basis!r}"
        raise ValueError(msg)
    return "calendar" if basis == "calendar" else "periods"


def _as_confidence(confidence: float) -> float:
    """Normalize and validate a VaR confidence level."""
    numeric = as_scalar_float(confidence, name="confidence")
    value = numeric / 100.0 if numeric > 1 else numeric
    if not 0 < value < 1:
        msg = f"confidence must be in (0, 1) or (0, 100), got {confidence}"
        raise ValueError(msg)
    return value


def _as_dispersion(policy: str) -> DispersionPolicy:
    """Validate a dispersion-check policy."""
    if policy not in {"std", "range"}:
        msg = f"dispersion must be 'std' or 'range', got {policy!r}"
        raise ValueError(msg)
    return "std" if policy == "std" else "range"


def _as_zero_loss(policy: str) -> ZeroLoss:
    """Validate a zero-gross-loss profit-factor policy."""
    if policy not in {"inf", "zero", "nan"}:
        msg = f"zero_loss must be 'inf', 'zero', or 'nan', got {policy!r}"
        raise ValueError(msg)
    return "inf" if policy == "inf" else ("zero" if policy == "zero" else "nan")


def _as_win_denominator(policy: str) -> WinRateDenominator:
    """Validate a win-rate denominator policy."""
    if policy not in {"observed", "all"}:
        msg = f"denominator must be 'observed' or 'all', got {policy!r}"
        raise ValueError(msg)
    return "observed" if policy == "observed" else "all"


def _check_annualization(annualization: float) -> None:
    """Validate a positive finite annualization factor."""
    if not np.isfinite(annualization) or annualization <= 0:
        msg = f"annualization must be finite and positive, got {annualization}"
        raise ValueError(msg)


def _first_last_finite(values: FloatArray) -> tuple[int, int, int] | None:
    """Return first/last finite indices and their count, or None."""
    observed = ~np.isnan(values)
    count = int(observed.sum())
    if count == 0:
        return None
    first = int(np.argmax(observed))
    last = int(values.size - 1 - np.argmax(observed[::-1]))
    return first, last, count


def _growth(values: FloatArray, first: int, last: int) -> float:
    """Return last/first growth for a price sample."""
    first_price = float(values[first])
    if first_price <= 0:
        return float("nan")
    return float(values[last]) / first_price


def total_return(values: object, *, kind: Kind = "prices", compounded: bool = True) -> float:
    """Calculate the total return.

    Args:
        values: Prices or simple returns.
        kind: ``"prices"`` or ``"returns"``.
        compounded: For returns input, compound the observed values; otherwise
            sum them.

    Returns:
        The total return, or NaN when there are no observations.
    """
    array = _as_values(values)
    series_kind = as_kind(kind)
    if series_kind == "returns":
        if not compounded:
            observed = array[~np.isnan(array)]
            return float(observed.sum()) if observed.size else float("nan")
        return comp(array, nan_policy="zero")
    endpoints = _first_last_finite(array)
    if endpoints is None:
        return float("nan")
    first, last, count = endpoints
    if count < _MIN_OBSERVATIONS:
        return float("nan")
    growth = _growth(array, first, last)
    return growth - 1.0


def cagr(
    values: object,
    dates: object | None = None,
    *,
    kind: Kind = "prices",
    basis: CagrBasis = "calendar",
    annualization: float = _DEFAULT_ANNUALIZATION,
    compounded: bool = True,
) -> float:
    """Calculate the compound annual growth rate.

    ``basis="calendar"`` uses the 365.25-day year fraction between observed
    endpoints.  ``basis="periods"`` uses the number of return periods divided
    by ``annualization``.

    Args:
        values: Prices or simple returns.
        dates: Strictly increasing dates; required for calendar basis.
        kind: ``"prices"`` or ``"returns"``.
        basis: ``"calendar"`` or ``"periods"``.
        annualization: Periods per year for the periods basis.
        compounded: Compound returns input; when ``False`` sum the observed
            returns instead.

    Returns:
        The annualized growth rate, or NaN when it is undefined.

    Raises:
        ValueError: If ``basis`` or ``kind`` is unsupported, calendar basis is
            requested without dates, or annualization is not positive.
    """
    array = _as_values(values)
    series_kind = as_kind(kind)
    cagr_basis = _as_cagr_basis(basis)
    _check_annualization(annualization)
    if cagr_basis == "calendar" and dates is None:
        msg = "dates are required for a calendar-basis CAGR"
        raise ValueError(msg)
    dates_array = (
        as_datetime64_ns(dates, n_obs=array.size, allow_empty=True) if dates is not None else None
    )
    observed = ~np.isnan(array)
    count = int(observed.sum())
    if count == 0:
        return float("nan")
    first = int(np.argmax(observed))
    last = int(array.size - 1 - np.argmax(observed[::-1]))
    if series_kind == "returns":
        total = (
            comp(array, nan_policy="zero")
            if compounded
            else float(np.nansum(array[~np.isnan(array)]))
        )
        wealth = 1.0 + total
        periods = count
    else:
        if count < _MIN_OBSERVATIONS:
            return float("nan")
        wealth = _growth(array, first, last)
        periods = count - 1
    if np.isnan(wealth) or wealth < 0:
        return float("nan")
    if cagr_basis == "calendar":
        assert dates_array is not None  # noqa: S101
        years = year_fraction(dates_array[first], dates_array[last])
    else:
        years = periods / annualization
    if years <= 0:
        return float("nan")
    return float(wealth ** (1.0 / years) - 1.0)


def anchored_cagr(
    prices: object,
    dates: object,
    years: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate a CAGR from the price at a calendar anchor to the last price.

    The anchor is the last date shifted back by ``years`` calendar years,
    clamped to a valid day of month.  A series that starts after the anchor has
    no defined lookback and yields NaN.

    Args:
        prices: Price levels.
        dates: Strictly increasing dates.
        years: Lookback length in calendar years.
        annualization: Periods per year for validation.

    Returns:
        The annualized lookback return, or NaN when undefined.

    Raises:
        ValueError: If ``years`` is not positive.
    """
    _check_annualization(annualization)
    if years < 1:
        msg = f"years must be positive, got {years}"
        raise ValueError(msg)
    values = _as_values(prices)
    dates_array = as_datetime64_ns(dates, n_obs=values.size, allow_empty=True)
    observed = ~np.isnan(values)
    if not bool(observed.any()):
        return float("nan")
    first = int(np.argmax(observed))
    last = int(values.size - 1 - np.argmax(observed[::-1]))
    if first == last:
        return float("nan")
    anchor = shift_months([dates_array[last]], -12 * years)[0]
    if dates_array[first] > anchor:
        return float("nan")
    candidates = np.flatnonzero(dates_array >= anchor)
    if candidates.size == 0:  # pragma: no cover - the first date already passed the anchor
        return float("nan")  # pragma: no cover
    start = int(candidates[0])
    if start > last:  # pragma: no cover - the last date is always a candidate
        return float("nan")  # pragma: no cover
    return cagr(
        values[start : last + 1],
        dates_array[start : last + 1],
        kind="prices",
        annualization=annualization,
    )


def mean_return(
    returns: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
) -> float:
    """Calculate the arithmetic mean return.

    Args:
        returns: Per-period simple returns.
        annualization: Periods per year.
        annualize: Scale the mean by ``annualization``.

    Returns:
        The mean return, or NaN when there are no observations.
    """
    _check_annualization(annualization)
    array = _as_values(returns)
    observed = array[~np.isnan(array)]
    if observed.size == 0:
        return float("nan")
    mean = float(observed.mean())
    return mean * annualization if annualize else mean


def volatility(
    returns: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
) -> float:
    """Calculate sample volatility with one degree of freedom.

    Args:
        returns: Per-period simple returns.
        annualization: Periods per year.
        annualize: Scale by ``sqrt(annualization)``.

    Returns:
        The volatility, or NaN with fewer than two observations.
    """
    _check_annualization(annualization)
    array = _as_values(returns)
    count = int(np.count_nonzero(~np.isnan(array)))
    if count < _MIN_OBSERVATIONS:
        return float("nan")
    standard_deviation = float(np.nanstd(array, ddof=1))
    return standard_deviation * float(np.sqrt(annualization)) if annualize else standard_deviation


def _risk_denominator(value: float, zero_risk: ZeroRisk) -> float:
    """Apply the zero-denominator policy."""
    if value == 0 and zero_risk == "nan":
        return float("nan")
    return value


def sharpe(
    returns: object,
    rf: float | object = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    drop_first_excess: bool = False,
    zero_risk: ZeroRisk = "nan",
    dispersion: DispersionPolicy = "std",
    smart: bool = False,
    smart_penalty: float | None = None,
) -> float:
    """Calculate the Sharpe ratio of excess returns.

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or per-period return series.
        annualization: Periods per year.
        annualize: Multiply the ratio by ``sqrt(annualization)``.
        drop_first_excess: Drop the first excess return when the risk-free rate
            is supplied as a price series.
        zero_risk: ``"nan"`` or ``"inf"`` when the excess return dispersion is
            exactly zero.
        dispersion: ``"std"`` checks the sample standard deviation; ``"range"``
            also treats a range within floating-point roundoff as no
            dispersion.
        smart: Multiply the denominator by the autocorrelation penalty.
        smart_penalty: Penalty override used when one series supplies the
            penalty for a whole frame; the first column is used.

    Returns:
        The Sharpe ratio, or NaN when it is undefined.

    Raises:
        ValueError: If ``zero_risk`` or ``dispersion`` is unsupported.
    """
    _check_annualization(annualization)
    policy = _as_zero_risk(zero_risk)
    dispersion_policy = _as_dispersion(dispersion)
    excess = excess_returns(returns, rf, annualization=annualization, drop_first=drop_first_excess)
    count = int(np.count_nonzero(~np.isnan(excess)))
    if count < _MIN_OBSERVATIONS:
        return float("nan")
    observed = excess[~np.isnan(excess)]
    if dispersion_policy == "range":
        maximum = float(observed.max())
        minimum = float(observed.min())
        spread = maximum - minimum
        tolerance = 4 * np.finfo(np.float64).eps
        if spread <= tolerance * abs(maximum) or spread <= tolerance * abs(minimum):
            return float("nan")
    mean = float(np.nanmean(excess))
    standard_deviation = _risk_denominator(float(np.nanstd(excess, ddof=1)), policy)
    if smart:
        standard_deviation *= autocorr_penalty(excess) if smart_penalty is None else smart_penalty
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = float(np.divide(mean, standard_deviation))
    return ratio * float(np.sqrt(annualization)) if annualize else ratio


def sortino(
    returns: object,
    rf: float | object = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    drop_first_excess: bool = False,
    zero_risk: ZeroRisk = "nan",
    smart: bool = False,
    smart_penalty: float | None = None,
) -> float:
    """Calculate the Sortino ratio using downside deviation.

    Downside deviation is ``sqrt(mean(min(excess, 0) ** 2))`` over all observed
    excess returns.

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or per-period return series.
        annualization: Periods per year.
        annualize: Multiply the ratio by ``sqrt(annualization)``.
        drop_first_excess: Drop the first excess return.
        zero_risk: ``"nan"`` or ``"inf"`` when downside deviation is exactly
            zero.
        smart: Multiply the downside deviation by the autocorrelation penalty.
        smart_penalty: Penalty override used when one series supplies the
            penalty for a whole frame; the first column is used.

    Returns:
        The Sortino ratio, or NaN when no excess return is observed.
    """
    _check_annualization(annualization)
    policy = _as_zero_risk(zero_risk)
    excess = excess_returns(returns, rf, annualization=annualization, drop_first=drop_first_excess)
    observed = excess[~np.isnan(excess)]
    if observed.size == 0:
        return float("nan")
    downside = float(np.sqrt(np.mean(np.minimum(observed, 0.0) ** 2)))
    if smart:
        downside *= autocorr_penalty(excess) if smart_penalty is None else smart_penalty
    denominator = _risk_denominator(downside, policy)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = float(np.divide(float(observed.mean()), denominator))
    return ratio * float(np.sqrt(annualization)) if annualize else ratio


def calmar(
    values: object,
    dates: object | None = None,
    *,
    kind: Kind = "prices",
    annualization: float = _DEFAULT_ANNUALIZATION,
    cagr_basis: CagrBasis = "calendar",
    drawdown_baseline: BaselinePolicy = "running_max",
    compounded: bool = True,
) -> float:
    """Calculate the Calmar ratio (CAGR divided by the absolute max drawdown).

    Returns input is first converted to a price path starting at 1.0; pass
    ``drawdown_baseline="explicit"`` to expose a first-period loss.

    Args:
        values: Prices or simple returns.
        dates: Dates, required for a calendar-basis CAGR.
        kind: ``"prices"`` or ``"returns"``.
        annualization: Periods per year for a periods-basis CAGR.
        cagr_basis: ``"calendar"`` or ``"periods"``.
        drawdown_baseline: Drawdown baseline policy.
        compounded: Compound returns input for the CAGR numerator.

    Returns:
        The Calmar ratio, or NaN when the CAGR or drawdown is undefined.
    """
    series_kind = as_kind(kind)
    array = _as_values(values)
    if series_kind == "returns":
        price_path = to_prices(array, start=1.0, nan_policy="zero")
        from_returns = True
    else:
        price_path = array
        from_returns = False
    growth_rate = cagr(
        array,
        dates,
        kind=series_kind,
        basis=cagr_basis,
        annualization=annualization,
        compounded=compounded,
    )
    worst = max_drawdown(price_path, baseline=drawdown_baseline, from_returns=from_returns)
    if np.isnan(growth_rate) or np.isnan(worst):
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.divide(growth_rate, abs(worst)))


def skew(returns: object) -> float:
    """Calculate pandas-compatible unbiased Fisher skewness.

    Args:
        returns: Per-period simple returns.

    Returns:
        The adjusted Fisher-Pearson standardized third moment, or NaN with
        fewer than three observations.
    """
    observed = _as_values(returns)
    observed = observed[~np.isnan(observed)]
    count = observed.size
    if count < _MIN_SKEW_OBSERVATIONS:
        return float("nan")
    adjusted = observed - observed.mean()
    second = float(np.sum(adjusted**2))
    third = float(np.sum(adjusted**3))
    second = 0.0 if abs(second) < _FPERR_TOLERANCE else second
    third = 0.0 if abs(third) < _FPERR_TOLERANCE else third
    if second == 0:
        return float("nan")
    coefficient = count * np.sqrt(count - 1) / (count - 2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return float(coefficient * third / second**1.5)


def kurtosis(returns: object) -> float:
    """Calculate pandas-compatible unbiased Fisher excess kurtosis.

    Args:
        returns: Per-period simple returns.

    Returns:
        The adjusted Fisher-Pearson standardized fourth moment, or NaN with
        fewer than four observations.
    """
    observed = _as_values(returns)
    observed = observed[~np.isnan(observed)]
    count = observed.size
    if count < _MIN_KURTOSIS_OBSERVATIONS:
        return float("nan")
    adjusted = observed - observed.mean()
    second = float(np.sum(adjusted**2))
    fourth = float(np.sum(adjusted**4))
    second = 0.0 if abs(second) < _FPERR_TOLERANCE else second
    fourth = 0.0 if abs(fourth) < _FPERR_TOLERANCE else fourth
    if second == 0:
        return float("nan")
    coefficient = 3 * (count - 1) ** 2 / ((count - 2) * (count - 3))
    numerator = count * (count + 1) * (count - 1) * fourth
    denominator = (count - 2) * (count - 3) * second**2
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return float(numerator / denominator - coefficient)


def _period_sample(
    returns: object,
    dates: object | None,
    freq: Frequency | None,
    *,
    compounded: bool,
) -> FloatArray:
    """Return raw or period-aggregated returns for a metric."""
    array = _as_values(returns)
    if freq is None:
        return array
    if dates is None:
        msg = "dates are required when aggregating returns"
        raise ValueError(msg)
    return grouped_returns(array, dates, freq, compounded=compounded).values


def best(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the best observed return, optionally within calendar periods.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when ``freq`` is given.
        freq: ``"week"``, ``"month"``, ``"year"``, ``"quarter"``, or ``None``.
        compounded: Compound returns within a period.

    Returns:
        The maximum return, or NaN when no observation exists.
    """
    sample = _period_sample(returns, dates, freq, compounded=compounded)
    observed = sample[~np.isnan(sample)]
    return float(observed.max()) if observed.size else float("nan")


def worst(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the worst observed return, optionally within calendar periods.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when ``freq`` is given.
        freq: ``"week"``, ``"month"``, ``"year"``, ``"quarter"``, or ``None``.
        compounded: Compound returns within a period.

    Returns:
        The minimum return, or NaN when no observation exists.
    """
    sample = _period_sample(returns, dates, freq, compounded=compounded)
    observed = sample[~np.isnan(sample)]
    return float(observed.min()) if observed.size else float("nan")


def win_rate(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
    compounded: bool = True,
    empty: Literal["nan", "zero"] = "nan",
) -> float:
    """Calculate the share of positive returns among non-zero returns.

    Missing observations are dropped before the calculation.  A sample with no
    non-zero return is reported as 0.0.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when ``freq`` is given.
        freq: ``"week"``, ``"month"``, ``"year"``, ``"quarter"``, or ``None``.
        compounded: Compound returns within a period.
        empty: Result when no observation exists: ``"nan"`` or ``"zero"``.

    Returns:
        The win rate in ``[0, 1]``.

    Raises:
        ValueError: If ``empty`` is unsupported.
    """
    if empty not in {"nan", "zero"}:
        msg = f"empty must be 'nan' or 'zero', got {empty!r}"
        raise ValueError(msg)
    sample = _period_sample(returns, dates, freq, compounded=compounded)
    observed = sample[~np.isnan(sample)]
    if observed.size == 0:
        return 0.0 if empty == "zero" else float("nan")
    non_zero = observed[observed != 0]
    if non_zero.size == 0:
        return 0.0
    return float(np.count_nonzero(observed > 0)) / float(non_zero.size)


def profit_factor(returns: object, *, zero_loss: ZeroLoss = "inf") -> float:
    """Calculate the profit factor (gross wins divided by gross losses).

    Args:
        returns: Per-period simple returns.
        zero_loss: Result when there are no losses: ``"inf"`` for the
            series convention, ``"zero"`` when there are wins (the frame
            convention), or ``"nan"``.

    Returns:
        The ratio, the configured value when there are wins and no losses, or
        0.0 when there are neither and ``zero_loss="inf"``.

    Raises:
        ValueError: If ``zero_loss`` is unsupported.
    """
    policy = _as_zero_loss(zero_loss)
    array = _as_values(returns)
    wins = float(np.nansum(np.where(array >= 0, array, 0.0)))
    losses = float(np.nansum(np.where(array < 0, -array, 0.0)))
    if losses == 0:
        if policy == "inf":
            return float("inf") if wins > 0 else 0.0
        if policy == "zero":
            return 0.0 if wins > 0 else float("nan")
        return float("nan")
    return wins / losses


def value_at_risk(
    returns: object,
    *,
    sigma: float = 1.0,
    confidence: float = 0.95,
    zero_scale: Literal["mean", "nan"] = "mean",
) -> float:
    """Calculate parametric normal Value at Risk.

    Args:
        returns: Per-period simple returns.
        sigma: Volatility multiplier.
        confidence: Confidence level in ``(0, 1)`` or ``(0, 100)``.
        zero_scale: Result when the sample standard deviation is exactly zero:
            ``"mean"`` (the degenerate normal limit) or ``"nan"``.

    Returns:
        The loss threshold as a (normally negative) return, or NaN with fewer
        than two observations.
    """
    array = _as_values(returns)
    observed = array[~np.isnan(array)]
    level = _as_confidence(confidence)
    if observed.size < _MIN_OBSERVATIONS:
        return float("nan")
    mean = float(observed.mean())
    standard_deviation = float(observed.std(ddof=1))
    if standard_deviation == 0.0 and zero_scale == "nan":
        return float("nan")
    quantile = NormalDist().inv_cdf(1.0 - level)
    return mean + sigma * standard_deviation * quantile


def conditional_value_at_risk(
    returns: object,
    *,
    sigma: float = 1.0,
    confidence: float = 0.95,
    method: CvarMethod = "normal",
) -> float:
    """Calculate Conditional Value at Risk (expected shortfall).

    Args:
        returns: Per-period simple returns.
        sigma: Volatility multiplier.
        confidence: Confidence level in ``(0, 1)`` or ``(0, 100)``.
        method: ``"normal"`` for the closed-form Gaussian expected shortfall or
            ``"historical"`` for the empirical tail mean.

    Returns:
        The expected shortfall, or NaN when it is undefined.

    Raises:
        ValueError: If ``method`` is unsupported.
    """
    if method not in {"normal", "historical"}:
        msg = f"method must be 'normal' or 'historical', got {method!r}"
        raise ValueError(msg)
    array = _as_values(returns)
    observed = array[~np.isnan(array)]
    level = _as_confidence(confidence)
    if observed.size == 0:
        return float("nan")
    alpha = 1.0 - level
    if method == "historical":
        threshold = float(np.quantile(observed, alpha))
        return float(observed[observed <= threshold].mean())
    mean = float(observed.mean())
    standard_deviation = (
        sigma * float(observed.std(ddof=1)) if observed.size >= _MIN_OBSERVATIONS else float("nan")
    )
    if standard_deviation == 0 or np.isnan(standard_deviation):
        return mean
    normal = NormalDist()
    z_score = normal.inv_cdf(alpha)
    return mean - standard_deviation * normal.pdf(z_score) / alpha


def avg_up_return(returns: object) -> float:
    """Return the mean positive return.

    Args:
        returns: Per-period simple returns.

    Returns:
        The mean of returns greater than zero, or NaN when none are positive.
    """
    observed = _as_values(returns)
    up = observed[observed > 0]
    return float(up.mean()) if up.size else float("nan")


def avg_down_return(returns: object) -> float:
    """Return the mean non-positive return.

    Includes zero returns.

    Args:
        returns: Per-period simple returns.

    Returns:
        The mean of returns at or below zero, or NaN when none exist.
    """
    observed = _as_values(returns)
    down = observed[observed <= 0]
    return float(down.mean()) if down.size else float("nan")


def positive_share(returns: object, *, exclude_first: bool = False) -> float:
    """Return the share of positive observations in a return sample.

    The denominator is the remaining sample size. ``exclude_first`` drops the
    first position before counting.

    Args:
        returns: Per-period simple returns.
        exclude_first: Drop the first position before counting.

    Returns:
        The positive share in ``[0, 1]``, or NaN when no position remains.
    """
    values = _as_values(returns)
    if exclude_first:
        values = values[1:]
    if values.size == 0:
        return float("nan")
    return float(np.count_nonzero(values > 0)) / float(values.size)


def win_year_rate(
    yearly_returns: object,
    *,
    exclude_first: bool = False,
    denominator: WinRateDenominator = "observed",
) -> float:
    """Calculate the share of positive calendar-year returns.

    Args:
        yearly_returns: Yearly returns.
        exclude_first: Drop the first observed year.
        denominator: ``"observed"`` divides by the non-missing count;
            ``"all"`` divides by every remaining position, including missing
            values.

    Returns:
        The win rate, or NaN when no position remains.

    Raises:
        ValueError: If ``denominator`` is unsupported.
    """
    policy = _as_win_denominator(denominator)
    values = _as_values(yearly_returns)
    if exclude_first:
        values = values[1:]
    if values.size == 0:
        return float("nan")
    wins = float(np.count_nonzero(values > 0))
    if policy == "all":
        return wins / float(values.size)
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return float("nan")
    return float(np.count_nonzero(observed > 0)) / float(observed.size)


def twelve_month_win_rate(prices: object, dates: object, *, resampled: bool = False) -> float:
    """Calculate the share of positive rolling twelve-month returns.

    Args:
        prices: Prices aligned with ``dates``.
        dates: Strictly increasing dates.
        resampled: Retain empty calendar months and compare the same month one
            year earlier.

    Returns:
        The win rate, or NaN when fewer than thirteen month-end observations
        exist.
    """
    rolling = (
        rolling_resampled_returns(prices, dates, window=12, freq="month")
        if resampled
        else rolling_12m_returns(prices, dates)
    )
    observed = rolling.values[~np.isnan(rolling.values)]
    if observed.size == 0:
        return float("nan")
    return float(np.count_nonzero(observed > 0)) / float(observed.size)


def annualized_total(total_return: float, years: float) -> float:
    """Annualize a total return over a year count.

    A terminal wealth below zero has no real-valued growth rate and yields
    NaN.  The growth factor is taken in absolute value for the non-negative
    range.

    Args:
        total_return: Cumulative total return.
        years: Elapsed years.

    Returns:
        The annualized growth rate, or NaN when undefined.
    """
    wealth = 1.0 + total_return
    if not np.isfinite(wealth) or not np.isfinite(years) or years <= 0 or wealth < 0:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return float(np.abs(wealth) ** (1.0 / years) - 1.0)


def cagr_from_total(total_return: float, n_obs: int, periods: float) -> float:
    """Annualize a total return from an observation count.

    Args:
        total_return: Cumulative total return.
        n_obs: Number of observed return periods.
        periods: Periods per year.

    Returns:
        The annualized growth rate, or NaN when undefined.

    Raises:
        ValueError: If ``periods`` is not positive.
    """
    if periods <= 0:
        msg = f"periods must be positive, got {periods}"
        raise ValueError(msg)
    return annualized_total(total_return, float(n_obs) / float(periods))


def autocorr_penalty(returns: object) -> float:
    """Calculate the autocorrelation penalty factor for risk ratios.

    Args:
        returns: Per-period simple returns.

    Returns:
        A penalty factor at or above one; exactly 1.0 when fewer than two
        observations exist or the lag-one correlation is undefined.
    """
    observed = _as_values(returns)
    observed = observed[~np.isnan(observed)]
    count = observed.size
    if count < _MIN_OBSERVATIONS:
        return 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        coefficient = float(np.abs(np.corrcoef(observed[:-1], observed[1:])[0, 1]))
    if np.isnan(coefficient):
        return 1.0
    lag = np.arange(1, count)
    correlations = ((count - lag) / count) * coefficient**lag
    return float(np.sqrt(1.0 + 2.0 * np.sum(correlations)))


def exposure(returns: object) -> float:
    """Calculate the share of periods with a non-zero return.

    The share is rounded up to the nearest percent.

    Args:
        returns: Per-period simple returns.

    Returns:
        The exposure in ``[0, 1]``.
    """
    array = _as_values(returns)
    observed = array[~np.isnan(array)]
    if observed.size == 0:
        return 0.0
    share = float(np.count_nonzero(observed != 0)) / float(observed.size)
    return float(math.ceil(share * 100.0)) / 100.0


def adjusted_sortino(
    returns: object,
    rf: float | object = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    smart: bool = False,
    smart_penalty: float | None = None,
) -> float:
    """Calculate the adjusted Sortino ratio (Sortino divided by sqrt(2)).

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or per-period rate series.
        annualization: Periods per year.
        annualize: Annualize the ratio.
        smart: Apply the autocorrelation penalty.
        smart_penalty: Penalty override for a whole frame.

    Returns:
        The adjusted ratio, or NaN when the Sortino ratio is undefined.
    """
    ratio = sortino(
        returns,
        rf,
        annualization=annualization,
        annualize=annualize,
        smart=smart,
        smart_penalty=smart_penalty,
    )
    return float(ratio / np.sqrt(2.0))


def probabilistic_sharpe_ratio(
    returns: object,
    rf: float | object = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = False,  # noqa: ARG001
    smart: bool = False,
) -> float:
    """Calculate the probabilistic Sharpe ratio.

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or per-period rate series.
        annualization: Periods per year.
        annualize: Accepted for compatibility and ignored; a probability has
            no annualized form.
        smart: Apply the autocorrelation penalty to the base Sharpe ratio.

    Returns:
        The probability that the true ratio exceeds zero, or NaN when it is
        undefined.
    """
    array = _as_values(returns)
    if array.size < _MIN_OBSERVATIONS:
        return float("nan")
    base = sharpe(
        array,
        rf,
        annualization=annualization,
        annualize=False,
        zero_risk="inf",
        smart=smart,
    )
    skewness = skew(array)
    raw_kurtosis = kurtosis(array) + 3.0
    # PSR uses sqrt(n - 1) over observed returns; skew/kurtosis/sharpe above
    # already drop NaNs, so the count must too (price-derived returns always
    # carry a leading NaN).
    denominator = float(np.count_nonzero(~np.isnan(array)) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        variance = (1.0 - skewness * base + ((raw_kurtosis - 1.0) / 4.0) * base**2) / denominator
        sigma = float(np.sqrt(variance))
        standard_error = float(np.divide(base, sigma))
    return float(NormalDist().cdf(standard_error))


def omega(
    returns: object,
    rf: float | object = 0.0,
    *,
    required_return: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the Omega ratio.

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or per-period rate series.
        required_return: Annualized threshold return, greater than -1.
        annualization: Periods per year.

    Returns:
        The ratio of gains above the threshold to losses below it, or NaN when
        fewer than two observations exist or no loss is observed.
    """
    array = _as_values(returns)
    if array.size < _MIN_OBSERVATIONS or required_return <= -1:
        return float("nan")
    excess = excess_returns(array, rf, annualization=annualization)
    threshold = (
        required_return
        if annualization == 1
        else float((1.0 + required_return) ** (1.0 / annualization) - 1.0)
    )
    deviations = excess - threshold
    numerator = float(np.nansum(deviations[deviations > 0.0]))
    denominator = -float(np.nansum(deviations[deviations < 0.0]))
    if denominator <= 0.0:
        return float("nan")
    return numerator / denominator


def gain_to_pain_ratio(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
) -> float:
    """Calculate Schwager's gain-to-pain ratio.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when aggregating.
        freq: Optional calendar frequency for summing returns before the ratio.

    Returns:
        Total gains divided by the absolute total of losses, or NaN when no
        loss is observed.

    Raises:
        ValueError: If ``freq`` is given without ``dates``.
    """
    array = _as_values(returns)
    if freq is None:
        sample = array
    else:
        if dates is None:
            msg = "dates are required when aggregating returns"
            raise ValueError(msg)
        sample = grouped_returns(array, dates, freq, compounded=False).values
    pain = -float(np.nansum(sample[sample < 0.0]))
    if pain == 0.0:
        return float("nan")
    return float(np.nansum(sample)) / pain


def avg_win_return(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the mean strictly positive return.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when ``freq`` is given.
        freq: Optional calendar frequency for aggregation.
        compounded: Compound returns within an aggregated period.

    Returns:
        The mean winning return, or NaN when no return is positive.
    """
    sample = _period_sample(returns, dates, freq, compounded=compounded)
    wins = sample[sample > 0.0]
    return float(wins.mean()) if wins.size else float("nan")


def avg_loss_return(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the mean strictly negative return.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when ``freq`` is given.
        freq: Optional calendar frequency for aggregation.
        compounded: Compound returns within an aggregated period.

    Returns:
        The mean losing return, or NaN when no return is negative.
    """
    sample = _period_sample(returns, dates, freq, compounded=compounded)
    losses = sample[sample < 0.0]
    return float(losses.mean()) if losses.size else float("nan")


def payoff_ratio(returns: object) -> float:
    """Calculate the payoff ratio (average win over absolute average loss).

    Args:
        returns: Per-period simple returns.

    Returns:
        The ratio, or NaN when either side of the trade distribution is
        undefined.
    """
    average_loss = avg_loss_return(returns)
    if np.isnan(average_loss) or average_loss == 0.0:
        return float("nan")
    return avg_win_return(returns) / abs(average_loss)


def win_loss_ratio(returns: object) -> float:
    """Calculate the win-loss ratio (an alias for the payoff ratio).

    Args:
        returns: Per-period simple returns.

    Returns:
        The payoff ratio.
    """
    return payoff_ratio(returns)


def tail_ratio(returns: object, *, cutoff: float = 0.95) -> float:
    """Calculate the ratio of the upper tail to the absolute lower tail.

    Args:
        returns: Per-period simple returns.
        cutoff: Upper quantile.

    Returns:
        The absolute ratio of quantiles, or NaN when the lower quantile is
        zero or missing.
    """
    observed = _as_values(returns)
    observed = observed[~np.isnan(observed)]
    if observed.size == 0:
        return float("nan")
    upper = float(np.quantile(observed, cutoff))
    lower = float(np.quantile(observed, 1.0 - cutoff))
    if np.isnan(upper) or np.isnan(lower) or lower == 0.0:
        return float("nan")
    return abs(upper / lower)


def outlier_win_ratio(returns: object, *, quantile: float = 0.99) -> float:
    """Calculate the upper-outlier ratio (quantile over mean non-negative return).

    Args:
        returns: Per-period simple returns.
        quantile: Outlier quantile.

    Returns:
        The ratio, or NaN when the non-negative mean is missing or zero.
    """
    observed = _as_values(returns)
    positive_mean = (
        float(observed[observed >= 0.0].mean()) if bool((observed >= 0.0).any()) else float("nan")
    )
    if np.isnan(positive_mean) or positive_mean == 0.0:
        return float("nan")
    return float(np.quantile(observed[~np.isnan(observed)], quantile)) / positive_mean


def outlier_loss_ratio(returns: object, *, quantile: float = 0.01) -> float:
    """Calculate the lower-outlier ratio (quantile over mean negative return).

    Args:
        returns: Per-period simple returns.
        quantile: Outlier quantile.

    Returns:
        The ratio, or NaN when the negative mean is missing or zero.
    """
    observed = _as_values(returns)
    negative_mean = (
        float(observed[observed < 0.0].mean()) if bool((observed < 0.0).any()) else float("nan")
    )
    if np.isnan(negative_mean) or negative_mean == 0.0:
        return float("nan")
    return float(np.quantile(observed[~np.isnan(observed)], quantile)) / negative_mean


def common_sense_ratio(returns: object, *, zero_loss: ZeroLoss = "inf") -> float:
    """Calculate the common-sense ratio (profit factor times tail ratio).

    Args:
        returns: Per-period simple returns.
        zero_loss: Profit-factor policy when no loss is observed.

    Returns:
        The product of the two ratios.
    """
    return profit_factor(returns, zero_loss=zero_loss) * tail_ratio(returns)


def cpc_index(returns: object, *, zero_loss: ZeroLoss = "inf") -> float:
    """Calculate the CPC index (profit factor times win rate times payoff).

    Args:
        returns: Per-period simple returns.
        zero_loss: Profit-factor policy when no loss is observed.

    Returns:
        The product of the three ratios.
    """
    return profit_factor(returns, zero_loss=zero_loss) * win_rate(returns) * win_loss_ratio(returns)


def _returns_or_converted(array: FloatArray) -> FloatArray:
    """Return the sample as simple returns, converting price-like levels.

    Price-like samples (detected exactly as the drawdown side detects
    them) are percentage-changed with the leading missing observation
    dropped, so price and return-equivalent inputs give identical totals,
    dispersion, and drawdown series.
    """
    if looks_like_prices(array):
        return prepare_returns(array, apply_rf=False)[1:]
    return array


def recovery_factor(returns: object, rf: float = 0.0) -> float:
    """Calculate the recovery factor (net total return over max drawdown).

    Args:
        returns: Per-period simple returns, or prices detected from the sample.
        rf: Scalar subtracted from the summed return.

    Returns:
        The ratio of the absolute total return to the absolute maximum
        drawdown, or NaN when the drawdown is zero or undefined.
    """
    array = _returns_or_converted(_as_values(returns))
    total = float(np.nansum(array)) - rf
    worst = auto_max_drawdown(array)
    if np.isnan(worst) or worst == 0.0:
        return float("nan")
    return abs(total) / abs(worst)


def _ulcer_from_drawdown(drawdown: FloatArray, size: int) -> float:
    """Return the Ulcer Index from an already computed drawdown series."""
    if drawdown.size == 0:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_square = np.divide(float(np.sum(drawdown**2)), float(size - 1))
        return float(np.sqrt(mean_square))


def ulcer_index(returns: object) -> float:
    """Calculate the Ulcer Index (root mean square drawdown).

    Args:
        returns: Per-period simple returns, or prices detected from the sample.

    Returns:
        The Ulcer Index.
    """
    array = _as_values(returns)
    return _ulcer_from_drawdown(auto_drawdown_series(array), array.size)


def _pain_from_drawdown(drawdown: FloatArray) -> float:
    """Return the Pain Index (mean absolute drawdown) from a drawdown series."""
    observed = drawdown[~np.isnan(drawdown)]
    if observed.size == 0:
        return float("nan")
    return float(np.mean(np.abs(observed)))


def pain_index(returns: object) -> float:
    """Calculate the Pain Index (mean absolute drawdown over all observations).

    Args:
        returns: Per-period simple returns, or prices detected from the sample.

    Returns:
        The Pain Index, or NaN for an empty or all-missing sample.
    """
    array = _as_values(returns)
    return _pain_from_drawdown(auto_drawdown_series(array))


def _drawdown_troughs(drawdown: FloatArray) -> FloatArray:
    """Return each underwater run's trough depth, deepest first."""
    underwater = drawdown < 0.0
    if not bool(underwater.any()):
        return np.empty(0, dtype=np.float64)
    padded = np.concatenate(([False], underwater, [False]))
    starts = np.flatnonzero(np.diff(padded.astype(np.int8)) == 1)
    filled = np.where(underwater, drawdown, np.inf)
    troughs = np.minimum.reduceat(filled, starts)
    troughs.sort()
    return troughs


def _drawdown_ratio_parts(
    values: object,
    dates: object | None,
    *,
    kind: Kind,
    annualization: float,
    cagr_basis: CagrBasis,
    drawdown_baseline: BaselinePolicy,
    compounded: bool,
) -> tuple[float, FloatArray]:
    """Return the CAGR numerator and drawdown series used by the drawdown ratios."""
    series_kind = as_kind(kind)
    array = _as_values(values)
    if series_kind == "returns":
        price_path = to_prices(array, start=1.0, nan_policy="zero")
        from_returns = True
    else:
        price_path = array
        from_returns = False
    growth_rate = cagr(
        array,
        dates,
        kind=series_kind,
        basis=cagr_basis,
        annualization=annualization,
        compounded=compounded,
    )
    drawdown = drawdown_series(price_path, baseline=drawdown_baseline, from_returns=from_returns)
    return growth_rate, drawdown


def pain_ratio(
    values: object,
    dates: object | None = None,
    *,
    kind: Kind = "prices",
    annualization: float = _DEFAULT_ANNUALIZATION,
    cagr_basis: CagrBasis = "calendar",
    drawdown_baseline: BaselinePolicy = "explicit",
    compounded: bool = True,
) -> float:
    """Calculate the Pain Ratio (CAGR divided by the Pain Index).

    The Pain Index here is the mean absolute drawdown under the explicit
    baseline — the same series :func:`pain_index` uses, so the denominator
    is exactly the Pain Index of the return-equivalent sample — averaging
    every observation rather than taking only the maximum as in
    :func:`calmar`.

    Args:
        values: Prices or simple returns.
        dates: Dates, required for a calendar-basis CAGR.
        kind: ``"prices"`` or ``"returns"``.
        annualization: Periods per year for a periods-basis CAGR.
        cagr_basis: ``"calendar"`` or ``"periods"``.
        drawdown_baseline: Drawdown baseline policy.
        compounded: Compound returns input for the CAGR numerator.

    Returns:
        The Pain Ratio, or NaN when the CAGR or Pain Index is undefined or
        the Pain Index is zero.
    """
    growth_rate, drawdown = _drawdown_ratio_parts(
        values,
        dates,
        kind=kind,
        annualization=annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
        compounded=compounded,
    )
    pain = _pain_from_drawdown(drawdown)
    if np.isnan(growth_rate) or np.isnan(pain) or pain == 0.0:
        return float("nan")
    return float(growth_rate / pain)


def sterling_ratio(
    values: object,
    dates: object | None = None,
    *,
    kind: Kind = "prices",
    annualization: float = _DEFAULT_ANNUALIZATION,
    cagr_basis: CagrBasis = "calendar",
    drawdown_baseline: BaselinePolicy = "explicit",
    compounded: bool = True,
    largest_drawdowns: int = 3,
    adjustment: float = 0.1,
) -> float:
    """Calculate the Sterling Ratio (CAGR over average largest drawdown).

    The denominator is the mean depth of the ``largest_drawdowns`` deepest
    drawdown episodes (peak to trough, an unrecovered final episode included)
    plus a fixed ``adjustment`` (conventionally 10%). With
    ``largest_drawdowns=1`` this is the Calmar-style ratio over the maximum
    drawdown plus the adjustment.

    Args:
        values: Prices or simple returns.
        dates: Dates, required for a calendar-basis CAGR.
        kind: ``"prices"`` or ``"returns"``.
        annualization: Periods per year for a periods-basis CAGR.
        cagr_basis: ``"calendar"`` or ``"periods"``.
        drawdown_baseline: Drawdown baseline policy.
        compounded: Compound returns input for the CAGR numerator.
        largest_drawdowns: Number of deepest episodes averaged; at least 1.
        adjustment: Fixed amount added to the average drawdown depth.

    Returns:
        The Sterling Ratio, or NaN when the CAGR is undefined or the
        denominator is zero.

    Raises:
        ValueError: If ``largest_drawdowns`` is not a positive integer or
            ``adjustment`` is negative or non-finite.
    """
    if isinstance(largest_drawdowns, bool) or int(largest_drawdowns) != largest_drawdowns:
        msg = "largest_drawdowns must be a positive integer"
        raise ValueError(msg)
    if largest_drawdowns < 1:
        msg = "largest_drawdowns must be at least 1"
        raise ValueError(msg)
    if not np.isfinite(adjustment) or adjustment < 0.0:
        msg = "adjustment must be finite and non-negative"
        raise ValueError(msg)
    growth_rate, drawdown = _drawdown_ratio_parts(
        values,
        dates,
        kind=kind,
        annualization=annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
        compounded=compounded,
    )
    if np.isnan(growth_rate):
        return float("nan")
    troughs = _drawdown_troughs(drawdown)
    average_largest = float(np.mean(np.abs(troughs[:largest_drawdowns]))) if troughs.size else 0.0
    denominator = average_largest + float(adjustment)
    if denominator == 0.0:
        return float("nan")
    return float(growth_rate / denominator)


def burke_ratio(
    values: object,
    dates: object | None = None,
    *,
    kind: Kind = "prices",
    annualization: float = _DEFAULT_ANNUALIZATION,
    cagr_basis: CagrBasis = "calendar",
    drawdown_baseline: BaselinePolicy = "explicit",
    compounded: bool = True,
    modified: bool = True,
) -> float:
    """Calculate the Burke Ratio (CAGR over the root sum of squared drawdowns).

    With ``modified=True`` (the PerformanceAnalytics form) the denominator is
    the root mean square drawdown, so the ratio does not shrink as the sample
    grows; with ``modified=False`` it is the root of the sum of squared
    pointwise drawdowns.

    Args:
        values: Prices or simple returns.
        dates: Dates, required for a calendar-basis CAGR.
        kind: ``"prices"`` or ``"returns"``.
        annualization: Periods per year for a periods-basis CAGR.
        cagr_basis: ``"calendar"`` or ``"periods"``.
        drawdown_baseline: Drawdown baseline policy.
        compounded: Compound returns input for the CAGR numerator.
        modified: Divide by the root mean square drawdown instead of the
            root of the sum of squared drawdowns.

    Returns:
        The Burke Ratio, or NaN when the CAGR is undefined or there is no
        drawdown.
    """
    growth_rate, drawdown = _drawdown_ratio_parts(
        values,
        dates,
        kind=kind,
        annualization=annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
        compounded=compounded,
    )
    if np.isnan(growth_rate):
        return float("nan")
    observed = drawdown[~np.isnan(drawdown)]
    sum_squares = float(np.sum(observed**2))
    if modified:
        denominator = float(np.sqrt(sum_squares / observed.size))
    else:
        denominator = float(np.sqrt(sum_squares))
    if denominator == 0.0 or np.isnan(denominator):
        return float("nan")
    return float(growth_rate / denominator)


def kappa_ratio(
    returns: object,
    rf: float | object = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    order: float = 3.0,
    annualize: bool = True,
) -> float:
    """Calculate the Kappa Ratio (mean excess return over a lower partial moment).

    ``kappa = mean(excess) / LPM_order(excess) ** (1 / order)`` where
    ``LPM_order`` averages ``max(-excess, 0) ** order`` over *all* observed
    excess returns (periods at or above the risk-free rate contribute zero
    but still count). Order 2 is the Sortino ratio, so
    ``kappa_ratio(r, rf, annualization=a, order=2)`` equals
    ``sortino(r, rf, annualization=a)``.

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or per-period return series.
        annualization: Periods per year.
        order: Lower-partial-moment order; must be positive and finite.
        annualize: Multiply the ratio by ``sqrt(annualization)``, as in
            :func:`sortino`. The Finance Toolkit / PerformanceAnalytics form
            is per-period (``annualize=False``).

    Returns:
        The Kappa Ratio, or NaN when no excess return is observed or the
        lower partial moment is zero.

    Raises:
        ValueError: If ``order`` is not positive and finite, or the
            annualization factor is not positive.
    """
    _check_annualization(annualization)
    exponent = float(order)
    if not np.isfinite(exponent) or exponent <= 0.0:
        msg = "order must be positive and finite"
        raise ValueError(msg)
    excess = excess_returns(returns, rf, annualization=annualization)
    observed = excess[~np.isnan(excess)]
    if observed.size == 0:
        return float("nan")
    downside = np.abs(np.minimum(observed, 0.0))
    lower_moment = float(np.mean(downside**exponent))
    if lower_moment == 0.0:
        return float("nan")
    ratio = float(observed.mean()) / float(lower_moment ** (1.0 / exponent))
    return ratio * float(np.sqrt(annualization)) if annualize else ratio


def serenity_index(returns: object, rf: float = 0.0) -> float:
    """Calculate the Serenity Index.

    Args:
        returns: Per-period simple returns, or prices detected from the sample.
        rf: Scalar subtracted from the summed return.

    Returns:
        The return divided by the drawdown-weighted pitfall measure, or NaN
        when it is undefined.
    """
    array = _returns_or_converted(_as_values(returns))
    observed = array[~np.isnan(array)]
    standard_deviation = (
        float(observed.std(ddof=1)) if observed.size >= _MIN_OBSERVATIONS else float("nan")
    )
    if np.isnan(standard_deviation) or standard_deviation == 0.0:
        return float("nan")
    drawdown = auto_drawdown_series(array)
    expected_shortfall = conditional_value_at_risk(drawdown, method="normal")
    ulcer = _ulcer_from_drawdown(drawdown, array.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        pitfall = -expected_shortfall / standard_deviation
        denominator = ulcer * pitfall
    if np.isnan(denominator) or denominator == 0.0:
        return float("nan")
    return (float(np.nansum(array)) - rf) / denominator


def window_return(
    returns: object,
    dates: object,
    *,
    months: int | None = None,
    since: Literal["month", "year"] | None = None,
    compounded: bool = True,
) -> float:
    """Calculate the compounded return over a trailing calendar window.

    Args:
        returns: Per-period simple returns.
        dates: Strictly increasing dates.
        months: Lookback length in calendar months.
        since: ``"month"`` for month-to-date or ``"year"`` for year-to-date.
        compounded: Compound the window; otherwise sum it.

    Returns:
        The window return (0.0 when the window is empty).

    Raises:
        ValueError: If neither or both of ``months`` and ``since`` are given.
    """
    array = _as_values(returns)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if array.size == 0:
        return 0.0
    mask = _window_mask(dates_array, months=months, since=since)
    subset = array[mask]
    if subset.size == 0:
        return 0.0
    if compounded:
        return comp(subset, nan_policy="zero")
    return float(np.nansum(subset))


def window_cagr(
    returns: object,
    dates: object,
    *,
    months: int | None = None,
    compounded: bool = True,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate a CAGR over a trailing calendar-month window.

    Args:
        returns: Per-period simple returns.
        dates: Strictly increasing dates.
        months: Lookback length in calendar months.
        compounded: Compound the window returns; otherwise sum them.
        annualization: Periods per year.

    Returns:
        The window CAGR, or NaN when undefined.
    """
    array = _as_values(returns)
    dates_array = as_datetime64_ns(dates, n_obs=array.size, allow_empty=True)
    if array.size == 0:
        return float("nan")
    mask = _window_mask(dates_array, months=months, since=None)
    return cagr(
        array[mask],
        dates_array[mask],
        kind="returns",
        basis="periods",
        annualization=annualization,
        compounded=compounded,
    )


def expected_return(
    returns: object,
    dates: object | None = None,
    *,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Calculate the geometric mean return per period.

    The result is ``prod(1 + r) ** (1 / n) - 1`` over the observed returns,
    which is the expected return for a period. When ``freq`` is given the
    returns are first aggregated into calendar periods.

    Args:
        returns: Per-period simple returns.
        dates: Dates, required when ``freq`` is given.
        freq: ``"week"``, ``"month"``, ``"quarter"``, ``"year"``, or ``None``.
        compounded: Compound returns within an aggregated period.

    Returns:
        The geometric mean return, or NaN when no observation exists.
    """
    sample = _period_sample(returns, dates, freq, compounded=compounded)
    observed = sample[~np.isnan(sample)]
    if observed.size == 0:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        growth = float(np.prod(1.0 + observed))
        return float(np.float_power(growth, 1.0 / observed.size) - 1.0)


def avg_nonzero_return(returns: object) -> float:
    """Return the mean return excluding exact zeros.

    Args:
        returns: Per-period simple returns.

    Returns:
        The mean of non-zero returns, or NaN when every observation is zero.
    """
    observed = _as_values(returns)
    observed = observed[~np.isnan(observed)]
    nonzero = observed[observed != 0.0]
    return float(nonzero.mean()) if nonzero.size else float("nan")


def profit_ratio(returns: object) -> float:
    """Calculate the profit ratio.

    The ratio combines the average win per winning period and the average
    loss per losing period: ``|mean(wins) / n_wins| / |mean(losses) / n_losses|``
    where wins include zero returns.

    Args:
        returns: Per-period simple returns.

    Returns:
        The ratio, 0.0 when no win is observed, or NaN when no loss is
        observed.
    """
    observed = _as_values(returns)
    wins = observed[observed >= 0.0]
    losses = observed[observed < 0.0]
    if wins.size == 0:
        return 0.0
    if losses.size == 0:
        return float("nan")
    win_ratio = abs(float(wins.mean()) / float(wins.size))
    loss_ratio = abs(float(losses.mean()) / float(losses.size))
    return win_ratio / loss_ratio


def risk_return_ratio(returns: object) -> float:
    """Calculate the mean return divided by sample volatility.

    Args:
        returns: Per-period simple returns.

    Returns:
        The ratio, or NaN with fewer than two observations or zero
        dispersion.
    """
    observed = _as_values(returns)
    observed = observed[~np.isnan(observed)]
    if observed.size < _MIN_OBSERVATIONS:
        return float("nan")
    standard_deviation = float(observed.std(ddof=1))
    if standard_deviation == 0.0:
        return float("nan")
    return float(observed.mean()) / standard_deviation


def ulcer_performance_index(returns: object, rf: float = 0.0) -> float:
    """Calculate the Ulcer Performance Index.

    Args:
        returns: Per-period simple returns.
        rf: Scalar subtracted from the compounded total return.

    Returns:
        The total return over the Ulcer Index, or NaN when the index or total
        is undefined or zero.
    """
    array = _as_values(returns)
    total = comp(array, nan_policy="zero")
    ulcer = ulcer_index(array)
    if np.isnan(total) or np.isnan(ulcer) or ulcer == 0.0:
        return float("nan")
    return (total - rf) / ulcer


def risk_adjusted_return(
    returns: object,
    rf: float | object = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    cagr_periods: float = _DEFAULT_ANNUALIZATION,
    compounded: bool = True,
) -> float:
    """Calculate the CAGR of excess returns divided by exposure.

    The risk-free rate is deannualized with ``annualization`` before being
    subtracted, while the CAGR itself uses ``cagr_periods``. The two
    annualization inputs are separate so callers can use different periods for
    the rate and the CAGR.

    Args:
        returns: Per-period simple returns.
        rf: Annualized scalar risk-free rate or aligned per-period series.
        annualization: Periods per year used to deannualize a scalar rate.
        cagr_periods: Periods per year used for the CAGR.
        compounded: Compound the excess returns; otherwise sum them.

    Returns:
        The risk-adjusted return, or NaN when exposure or the CAGR is
        undefined.

    Raises:
        ValueError: If either period count is not positive.
    """
    if cagr_periods <= 0:
        msg = f"cagr_periods must be positive, got {cagr_periods}"
        raise ValueError(msg)
    _check_annualization(annualization)
    excess = excess_returns(returns, rf, annualization=annualization)
    growth = cagr(
        excess,
        kind="returns",
        basis="periods",
        annualization=cagr_periods,
        compounded=compounded,
    )
    share = exposure(excess)
    if np.isnan(growth) or share == 0.0:
        return float("nan")
    return growth / share


def kelly_criterion(returns: object) -> float:
    """Calculate the fixed-odds Kelly fraction.

    The fraction is ``p - q / b`` where ``p`` is the win rate, ``q = 1 - p``
    and ``b`` is the payoff ratio.

    Args:
        returns: Per-period simple returns.

    Returns:
        The Kelly fraction, or NaN when the payoff ratio is undefined or
        zero.
    """
    ratio = payoff_ratio(returns)
    win_probability = win_rate(returns, empty="zero")
    if np.isnan(ratio) or ratio == 0.0:
        return float("nan")
    return (ratio * win_probability - (1.0 - win_probability)) / ratio


def risk_of_ruin(returns: object) -> float:
    """Calculate the gambler's-ruin probability.

    The probability is ``((1 - p) / (1 + p)) ** n`` for win rate ``p`` and
    observed count ``n``.

    Args:
        returns: Per-period simple returns.

    Returns:
        The probability in ``[0, 1]``.
    """
    array = _as_values(returns)
    count = int(np.count_nonzero(~np.isnan(array)))
    win_probability = win_rate(array, empty="zero")
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(((1.0 - win_probability) / (1.0 + win_probability)) ** count)


def _paired_samples(returns: object, benchmark: object) -> tuple[FloatArray, FloatArray]:
    """Return the joint non-missing samples of two aligned series."""
    left = _as_values(returns)
    right = _as_values(benchmark)
    if left.size != right.size:
        msg = f"returns length {left.size} does not match benchmark length {right.size}"
        raise ValueError(msg)
    observed = ~np.isnan(left) & ~np.isnan(right)
    return left[observed], right[observed]


def correlation(returns: object, benchmark: object) -> float:
    """Calculate the Pearson correlation with a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        The correlation, or NaN with fewer than two paired observations or a
        constant sample.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    if left.size < _MIN_OBSERVATIONS:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.corrcoef(left, right)[0, 1])


def r_squared(returns: object, benchmark: object) -> float:
    """Calculate the coefficient of determination against a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        The squared Pearson correlation, or NaN when undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    value = correlation(returns, benchmark)
    return float(value**2) if not np.isnan(value) else float("nan")


def beta(returns: object, benchmark: object) -> float:
    """Calculate the benchmark beta.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        The covariance over benchmark variance, or NaN with fewer than two
        paired observations or zero benchmark variance.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    if left.size < _MIN_OBSERVATIONS:
        return float("nan")
    covariance = np.cov(left, right)
    variance = float(covariance[1, 1])
    if variance == 0.0 or np.isnan(variance):
        return float("nan")
    return float(covariance[0, 1]) / variance


def alpha(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the annualized benchmark alpha.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year.

    Returns:
        ``(mean(returns) - beta * mean(benchmark)) * annualization``, or NaN
        when beta is undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    _check_annualization(annualization)
    left, right = _paired_samples(returns, benchmark)
    sensitivity = beta(left, right)
    if np.isnan(sensitivity):
        return float("nan")
    return (float(left.mean()) - sensitivity * float(right.mean())) * annualization


def information_ratio(returns: object, benchmark: object) -> float:
    """Calculate the information ratio against a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        The mean active return over its sample standard deviation, 0.0 when
        the active return has zero dispersion, or NaN when it is undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    active = left - right
    if active.size < _MIN_OBSERVATIONS:
        return float("nan")
    standard_deviation = float(active.std(ddof=1))
    if standard_deviation == 0.0:
        return 0.0
    return float(active.mean()) / standard_deviation


def treynor_ratio(
    returns: object,
    benchmark: object,
    rf: float = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the Treynor ratio against a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        rf: Scalar subtracted from the compounded total return.
        annualization: Periods per year used by the beta estimate.

    Returns:
        The excess total return over beta, or 0.0 when beta is zero or
        undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    _check_annualization(annualization)
    sensitivity = beta(returns, benchmark)
    if np.isnan(sensitivity) or sensitivity == 0.0:
        return 0.0
    return (comp(returns, nan_policy="zero") - rf) / sensitivity


def _longest_run(flags: object) -> int:
    """Return the length of the longest run of true values."""
    values = np.asarray(flags, dtype=bool)
    if not bool(values.any()):
        return 0
    padded = np.concatenate(([False], values, [False]))
    changes = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts = changes[0::2]
    ends = changes[1::2]
    return int(np.max(ends - starts))


def consecutive_wins(returns: object) -> int:
    """Return the longest run of strictly positive returns.

    Args:
        returns: Per-period simple returns.

    Returns:
        The streak length; missing observations break a run.
    """
    observed = _as_values(returns)
    return _longest_run(observed > 0.0)


def consecutive_losses(returns: object) -> int:
    """Return the longest run of strictly negative returns.

    Args:
        returns: Per-period simple returns.

    Returns:
        The streak length; missing observations break a run.
    """
    observed = _as_values(returns)
    return _longest_run(observed < 0.0)


def _window_mask(
    dates: DateArray,
    *,
    months: int | None,
    since: Literal["month", "year"] | None,
) -> BoolArray:
    """Return the trailing-window mask for ``dates``.

    A ``months`` lookback excludes the anchor date itself: a return dated
    on the anchor belongs to the period ending on the anchor, so the
    trailing ``months`` periods are those strictly after it.  ``since``
    windows include the period-start date.
    """
    anchor = _window_anchor(dates, months=months, since=since)
    if months is not None:
        return dates > anchor
    return dates >= anchor


def _window_anchor(
    dates: DateArray,
    *,
    months: int | None,
    since: Literal["month", "year"] | None,
) -> np.datetime64:
    """Return the inclusive start date of a trailing window."""
    if (months is None) == (since is None):
        msg = "exactly one of months or since is required"
        raise ValueError(msg)
    last = dates[-1]
    if months is not None:
        if isinstance(months, (bool, np.bool_)):
            msg = f"months must be an integer, got {months!r}"
            raise TypeError(msg)
        if months < 0:
            msg = f"months must be non-negative, got {months}"
            raise ValueError(msg)
        return shift_months([last], -months)[0]
    if since not in {"month", "year"}:
        msg = f"since must be 'month' or 'year', got {since!r}"
        raise ValueError(msg)
    return period_start([last], since)[0]
