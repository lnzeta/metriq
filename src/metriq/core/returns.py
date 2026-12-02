"""Price/return conversions, compounding, and excess returns.

NaN behaviour is explicit: differences propagate NaN (a return needs both
prices), while cumulative helpers accept either ``"zero"`` (missing
observations carry the equity curve) or ``"propagate"``.
"""

from __future__ import annotations

from typing import Literal, cast

import numpy as np

from metriq.core.types import FloatArray, as_float64_1d

type ReturnKind = Literal["simple", "log"]
type FillPolicy = Literal["zero", "propagate"]


def _as_returns(values: object) -> FloatArray:
    """Validate a return array without requiring a non-empty sample."""
    return as_float64_1d(values, name="returns", allow_empty=True, allow_all_nan=True)


def as_prices(values: object, *, name: str = "prices") -> FloatArray:
    """Validate positive prices for return conversion.

    Args:
        values: Price array-like.
        name: Input name used in error messages.

    Returns:
        The validated price array.

    Raises:
        ValueError: If any observed price is not strictly positive.
    """
    prices = as_float64_1d(values, name=name, allow_empty=True)
    observed = prices[~np.isnan(prices)]
    if observed.size > 0 and bool((observed <= 0).any()):
        msg = "prices must be strictly positive where observed"
        raise ValueError(msg)
    return prices


def as_return_kind(kind: str) -> ReturnKind:
    """Validate a return kind string.

    Args:
        kind: ``"simple"`` or ``"log"``.

    Returns:
        The validated kind.

    Raises:
        ValueError: If ``kind`` is not supported.
    """
    if kind not in {"simple", "log"}:
        msg = f"kind must be 'simple' or 'log', got {kind!r}"
        raise ValueError(msg)
    return "simple" if kind == "simple" else "log"


def as_fill_policy(policy: str) -> FillPolicy:
    """Validate a NaN fill policy.

    Args:
        policy: ``"zero"`` or ``"propagate"``.

    Returns:
        The validated policy.

    Raises:
        ValueError: If ``policy`` is not supported.
    """
    if policy not in {"zero", "propagate"}:
        msg = f"nan_policy must be 'zero' or 'propagate', got {policy!r}"
        raise ValueError(msg)
    return "zero" if policy == "zero" else "propagate"


def _simple_returns(values: FloatArray) -> FloatArray:
    """Calculate simple returns from an already-validated array."""
    result = np.full(values.size, np.nan, dtype=np.float64)
    if values.size > 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            result[1:] = values[1:] / values[:-1] - 1.0
    return result


def _log_returns(values: FloatArray) -> FloatArray:
    """Calculate log returns from an already-validated array."""
    result = np.full(values.size, np.nan, dtype=np.float64)
    if values.size > 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            result[1:] = np.log1p(values[1:] / values[:-1] - 1.0)
    return result


def simple_returns(prices: object) -> FloatArray:
    """Calculate simple returns ``p[t] / p[t-1] - 1``.

    The first position is always NaN; a missing endpoint makes that return NaN.

    Args:
        prices: Strictly positive prices.

    Returns:
        A float array of simple returns with the same length as ``prices``.
    """
    return _simple_returns(as_prices(prices))


def log_returns(prices: object) -> FloatArray:
    """Calculate log returns ``ln(p[t] / p[t-1])``.

    Args:
        prices: Strictly positive prices.

    Returns:
        A float array of log returns with the first position NaN.
    """
    return _log_returns(as_prices(prices))


def simple_returns_unchecked(prices: object) -> FloatArray:
    """Calculate simple returns without positive-price validation.

    Compatibility adapters accept non-positive price levels for bankrupt or
    zero-price equity curves. The official API keeps using
    :func:`simple_returns`.

    Args:
        prices: Price levels, possibly non-positive.

    Returns:
        A float array of simple returns with the first position NaN.
    """
    return _simple_returns(as_float64_1d(prices, name="prices", allow_empty=True))


def log_returns_unchecked(prices: object) -> FloatArray:
    """Calculate log returns without positive-price validation.

    Args:
        prices: Price levels, possibly non-positive.

    Returns:
        A float array of log returns with the first position NaN.
    """
    return _log_returns(as_float64_1d(prices, name="prices", allow_empty=True))


def to_returns(prices: object, *, kind: ReturnKind = "simple") -> FloatArray:
    """Convert prices to simple or log returns with an explicit kind.

    Args:
        prices: Strictly positive prices.
        kind: ``"simple"`` or ``"log"``.

    Returns:
        A return array with the first position NaN.

    Raises:
        ValueError: If ``kind`` is unsupported.
    """
    return_kind = as_return_kind(kind)
    return simple_returns(prices) if return_kind == "simple" else log_returns(prices)


def to_prices(
    returns: object,
    *,
    kind: ReturnKind = "simple",
    start: float = 100.0,
    prepend_baseline: bool = False,
    nan_policy: FillPolicy = "zero",
) -> FloatArray:
    """Convert returns to a price index.

    With ``prepend_baseline=False`` the output has the same length as the input
    and begins at ``start * (1 + r[0])`` (or ``start`` when ``r[0]`` is
    missing).  With ``prepend_baseline=True`` an explicit ``start`` row is
    prepended, so every observed return, including the first, can be recovered
    by :func:`simple_returns` or :func:`log_returns`.

    Args:
        returns: Simple or log returns.
        kind: ``"simple"`` or ``"log"``.
        start: Starting price level.
        prepend_baseline: Prepend an explicit baseline row.
        nan_policy: ``"zero"`` treats a missing return as flat; ``"propagate"``
            makes every later level missing.

    Returns:
        A price array.

    Raises:
        ValueError: If ``kind`` or ``nan_policy`` is unsupported, ``start`` is
            not finite and positive, or an observed log return is not greater
            than -1.
    """
    values = _as_returns(returns)
    return_kind = as_return_kind(kind)
    policy = as_fill_policy(nan_policy)
    if not np.isfinite(start) or start <= 0:
        msg = f"start must be finite and positive, got {start}"
        raise ValueError(msg)
    if return_kind == "log":
        observed = values[~np.isnan(values)]
        if observed.size > 0 and bool((observed <= -1).any()):
            msg = "log returns must be greater than -1"
            raise ValueError(msg)
        factors = np.exp(values) if policy == "propagate" else np.exp(np.nan_to_num(values))
    else:
        growth = 1.0 + values
        factors = growth if policy == "propagate" else np.where(np.isnan(growth), 1.0, growth)
    path = np.cumprod(factors) * start
    if not prepend_baseline:
        return path
    return np.concatenate((np.array([start], dtype=np.float64), path))


def comp(
    returns: object,
    *,
    kind: ReturnKind = "simple",
    nan_policy: FillPolicy = "propagate",
) -> float:
    """Calculate the total compounded return.

    Args:
        returns: Simple or log returns.
        kind: ``"simple"`` or ``"log"``.
        nan_policy: ``"propagate"`` returns NaN when any observation is missing;
            ``"zero"`` skips missing observations.

    Returns:
        The compounded return, or NaN when there is no observation.
    """
    values = _as_returns(returns)
    return_kind = as_return_kind(kind)
    policy = as_fill_policy(nan_policy)
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return float("nan")
    if policy == "propagate" and observed.size != values.size:
        return float("nan")
    if return_kind == "log":
        return float(np.expm1(observed.sum()))
    return float(np.prod(1.0 + observed) - 1.0)


def compsum(
    returns: object,
    *,
    kind: ReturnKind = "simple",
    nan_policy: FillPolicy = "zero",
) -> FloatArray:
    """Calculate cumulative compounded returns.

    Args:
        returns: Simple or log returns.
        kind: ``"simple"`` or ``"log"``.
        nan_policy: ``"zero"`` carries the equity curve through missing
            observations; ``"propagate"`` begins returning NaN at the first gap.

    Returns:
        A cumulative return array with the same length as the input.
    """
    values = _as_returns(returns)
    return_kind = as_return_kind(kind)
    policy = as_fill_policy(nan_policy)
    if policy == "propagate":
        filled = values.copy()
        missing = np.isnan(filled)
        if bool(missing.any()):
            filled[np.argmax(missing) :] = np.nan
    else:
        filled = np.nan_to_num(values, nan=0.0)
    if return_kind == "log":
        return np.cumsum(filled)
    return np.cumprod(1.0 + filled) - 1.0


def as_lenient_values(values: object, *, name: str = "values") -> FloatArray:
    """Validate a 1D numeric sample, mapping infinities to NaN.

    Compatibility adapters accept price/return series that contain positive
    or negative infinity; those adapters replace the values with NaN before
    computing. The strict core validators reject infinity, so this helper is
    the single entry point for that cleanup.

    Args:
        values: Array-like numeric input of one dimension.
        name: Input name used in error messages.

    Returns:
        A contiguous float64 array with infinitesimals replaced by NaN.

    Raises:
        TypeError: If the input dtype is not integer or floating point.
        ValueError: If the input is not 1D.
    """
    result = np.array(
        as_float64_1d(
            values,
            name=name,
            allow_empty=True,
            allow_all_nan=True,
            allow_infinity=True,
        ),
        dtype=np.float64,
        copy=True,
    )
    result[np.isinf(result)] = np.nan
    return result


def looks_like_returns(values: object) -> bool:
    """Report whether a sample is read as returns by the heuristic.

    The heuristic treats a sample as returns when any observed value is
    negative or the maximum observed value is below one.
    Missing observations are ignored.

    Args:
        values: Numeric array-like.

    Returns:
        ``True`` when the sample has a negative value or a maximum below one.
    """
    array = as_lenient_values(values)
    observed = array[~np.isnan(array)]
    if observed.size == 0:
        return False
    return bool(observed.min() < 0 or observed.max() < 1)


def looks_like_prices(values: object) -> bool:
    """Report whether a sample needs percentage-change conversion.

    The preparation treats a sample as price levels when its minimum is
    non-negative and its maximum exceeds one. Missing and non-finite values are
    ignored.

    Args:
        values: Numeric array-like.

    Returns:
        ``True`` when the sample looks like price levels.
    """
    array = as_lenient_values(values)
    observed = array[~np.isnan(array)]
    if observed.size == 0:
        return False
    return bool(observed.min() >= 0 and observed.max() > 1)


def prepare_returns(
    values: object,
    rf: float | object = 0.0,
    annualization: float | None = None,
    *,
    apply_rf: bool = True,
) -> FloatArray:
    """Convert a price/return series into cleaned returns.

    Price-like samples are converted with percentage changes; infinities are
    replaced by NaN.  When ``apply_rf`` is true a scalar annualized risk-free
    rate is deannualized with ``annualization`` and subtracted, while an array
    rate is treated as an aligned per-period series.

    Args:
        values: Prices or simple returns.
        rf: Annualized scalar risk-free rate or per-period rate series.
        annualization: Periods per year used to deannualize a scalar rate.
        apply_rf: Subtract the risk-free rate from the prepared returns.

    Returns:
        Cleaned per-period simple returns.

    Raises:
        ValueError: If a non-zero scalar ``rf`` is supplied without
            ``annualization``.
    """
    array = as_lenient_values(values, name="returns")
    if looks_like_prices(array):
        result = np.full(array.size, np.nan, dtype=np.float64)
        if array.size > 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                result[1:] = array[1:] / array[:-1] - 1.0
        array = result
    array[np.isinf(array)] = np.nan
    if not apply_rf:
        return array
    if np.isscalar(rf) and float(cast("float", rf)) == 0.0:
        return array
    return excess_returns(array, rf, annualization=annualization)


def deannualize_rates(rates: object, annualization: float) -> FloatArray:
    """Convert annualized rates into per-period rates.

    Args:
        rates: Annualized rate array.
        annualization: Periods per year.

    Returns:
        Per-period rates ``(1 + rate) ** (1 / annualization) - 1``.

    Raises:
        ValueError: If ``annualization`` is not positive.
    """
    if annualization <= 0:
        msg = f"annualization must be positive, got {annualization}"
        raise ValueError(msg)
    array = as_lenient_values(rates, name="rates")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.power(1.0 + array, 1.0 / annualization) - 1.0


def _scalar_excess(
    values: FloatArray,
    rf: object,
    annualization: float | None,
) -> FloatArray:
    """Subtract a deannualized scalar risk-free rate."""
    scalar = float(cast("float", rf))
    if not np.isfinite(scalar):
        msg = f"rf must be finite, got {scalar}"
        raise ValueError(msg)
    if scalar != 0 and annualization is None:
        msg = "annualization is required for a non-zero scalar rf"
        raise ValueError(msg)
    if annualization is not None and annualization <= 0:
        msg = f"annualization must be positive, got {annualization}"
        raise ValueError(msg)
    rate = (
        0.0
        if scalar == 0 or annualization is None
        else (1.0 + scalar) ** (1.0 / annualization) - 1.0
    )
    return values - rate


def _series_excess(values: FloatArray, rf: object) -> FloatArray:
    """Subtract an already-aligned per-period risk-free series."""
    rate_series = as_float64_1d(rf, name="rf", allow_empty=True, allow_all_nan=True)
    if rate_series.size != values.size:
        msg = f"rf length {rate_series.size} does not match returns length {values.size}"
        raise ValueError(msg)
    return values - rate_series


def excess_returns(
    returns: object,
    rf: float | object,
    *,
    annualization: float | None = None,
    drop_first: bool = False,
) -> FloatArray:
    """Subtract a risk-free rate from returns.

    A scalar ``rf`` is annualized and deannualized with
    ``(1 + rf) ** (1 / annualization) - 1``.  An array ``rf`` is treated as a
    per-period return series already aligned positionally with ``returns``.

    Args:
        returns: Per-period returns.
        rf: Annualized scalar rate or per-period return series.
        annualization: Periods per year, required for a non-zero scalar ``rf``.
        drop_first: Mark the first excess return missing. This handles a
            risk-free *price* series that contributes a leading NaN return.

    Returns:
        Excess returns with the same length as ``returns``.

    Raises:
        ValueError: If a non-zero scalar ``rf`` is supplied without
            ``annualization``, or ``annualization`` is not positive.
    """
    values = _as_returns(returns)
    result = (
        _scalar_excess(values, rf, annualization) if np.isscalar(rf) else _series_excess(values, rf)
    )
    if drop_first and result.size > 0:
        result[0] = np.nan
    return result
