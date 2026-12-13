"""Rolling-window performance metrics.

Every function returns a one-dimensional ``float64`` array aligned with the
input observations.  The first ``window - 1`` entries are ``nan`` because a
full window is required by default.  ``min_periods`` relaxes that rule, in
which case the leading partial windows may be reported once enough
observations are available.

Two missing-value policies are supported.  ``"propagate"`` (the default)
returns ``nan`` for any window that contains a missing observation.
``"omit"`` drops missing observations inside the window and computes the
statistic from the remainder. ``min_periods`` always counts observations
that remain after the policy is applied.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from metriq.core.returns import excess_returns

if TYPE_CHECKING:
    from collections.abc import Iterator

from metriq.core.types import (
    BoolArray,
    FloatArray,
    IntArray,
    as_float64_1d,
    as_kind,
)

type RollingNanPolicy = Literal["propagate", "omit"]
type RollingAlphaBasis = Literal["geometric", "arithmetic"]

_DEFAULT_ANNUALIZATION = 252.0
_NAN_POLICIES = frozenset({"propagate", "omit"})
_ALPHA_BASES = frozenset({"geometric", "arithmetic"})
_WINDOW_CHUNK = 4096
_MIN_PAIR_OBSERVATIONS = 2
# First-call work threshold for the non-decomposable rolling max-drawdown
# kernels: below it the numba import + JIT cost is not amortized.  Once a
# kernel has compiled in this process it dispatches at the lower threshold.
_NUMBA_MIN_WORK = 50_000_000
_NUMBA_COMPILED_MIN_WORK = 1_000_000
_NUMBA_STATE: dict[str, Any] = {}


def _numba_backend() -> Any:
    """Return the optional numba backend, importing it at most once."""
    if "backend" not in _NUMBA_STATE:
        try:
            from metriq.optional import numba as backend  # noqa: PLC0415
        except ImportError:
            backend = None
        _NUMBA_STATE["backend"] = backend
    return _NUMBA_STATE["backend"]


def _numba_compiled_kernels() -> set[str]:
    """Return the set of numba kernels compiled in this process."""
    compiled: set[str] = _NUMBA_STATE.setdefault("compiled", set())
    return compiled


def _numba_eligible(
    size: int,
    window: int,
    minimum: int | None,
    policy: str,
    kernel: str,
) -> bool:
    """Return whether a rolling workload should dispatch to ``kernel``."""
    if minimum is not None or policy != "propagate":
        return False
    threshold = _NUMBA_COMPILED_MIN_WORK if kernel in _numba_compiled_kernels() else _NUMBA_MIN_WORK
    return size * window >= threshold


def _as_values(values: object) -> FloatArray:
    """Validate a possibly empty, possibly all-missing sample."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def _as_nan_policy(policy: str) -> RollingNanPolicy:
    """Validate a rolling missing-value policy."""
    if policy not in _NAN_POLICIES:
        msg = f"nan_policy must be 'propagate' or 'omit', got {policy!r}"
        raise ValueError(msg)
    return "propagate" if policy == "propagate" else "omit"


def _as_alpha_basis(basis: str) -> RollingAlphaBasis:
    """Validate an alpha compounding convention."""
    if basis not in _ALPHA_BASES:
        msg = f"alpha_basis must be 'geometric' or 'arithmetic', got {basis!r}"
        raise ValueError(msg)
    return "geometric" if basis == "geometric" else "arithmetic"


def _check_window(window: int) -> int:
    """Validate a strictly positive integer window."""
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        msg = f"window must be an integer, got {window!r}"
        raise TypeError(msg)
    value = int(window)
    if value < 1:
        msg = f"window must be positive, got {value}"
        raise ValueError(msg)
    return value


def _check_min_periods(min_periods: int | None, window: int) -> int | None:
    """Validate a minimum-observation count for a window."""
    if min_periods is None:
        return None
    if isinstance(min_periods, bool) or not isinstance(min_periods, (int, np.integer)):
        msg = f"min_periods must be an integer or None, got {min_periods!r}"
        raise TypeError(msg)
    value = int(min_periods)
    if value < 1 or value > window:
        msg = f"min_periods must be between 1 and window ({window}), got {value}"
        raise ValueError(msg)
    return value


def _check_annualization(annualization: float) -> float:
    """Validate a positive finite annualization factor."""
    value = float(annualization)
    if not np.isfinite(value) or value <= 0:
        msg = f"annualization must be finite and positive, got {annualization}"
        raise ValueError(msg)
    return value


def _check_ddof(ddof: int) -> int:
    """Validate a non-negative integer delta degrees of freedom."""
    if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)):
        msg = f"ddof must be an integer, got {ddof!r}"
        raise TypeError(msg)
    value = int(ddof)
    if value < 0:
        msg = f"ddof must be non-negative, got {value}"
        raise ValueError(msg)
    return value


def _as_finite_scalar(value: float, *, name: str) -> float:
    """Validate a finite scalar parameter."""
    numeric = float(value)
    if not np.isfinite(numeric):
        msg = f"{name} must be finite, got {value}"
        raise ValueError(msg)
    return numeric


def _as_pair(returns: object, benchmark: object) -> tuple[FloatArray, FloatArray]:
    """Validate two equally sized return samples."""
    left = _as_values(returns)
    right = _as_values(benchmark)
    if left.size != right.size:
        msg = f"returns length {left.size} does not match benchmark length {right.size}"
        raise ValueError(msg)
    return left, right


def _prefix_sums(values: FloatArray) -> FloatArray:
    """Return prefix sums with a leading zero."""
    prefix = np.zeros(values.size + 1, dtype=np.float64)
    np.cumsum(values, out=prefix[1:])
    return prefix


def _window_sums(values: FloatArray, starts: IntArray) -> FloatArray:
    """Sum zero-filled values over windows identified by their starts."""
    prefix = _prefix_sums(values)
    return prefix[1:] - prefix[starts]


def _window_starts(size: int, window: int) -> tuple[IntArray, IntArray]:
    """Return window start indices and available sizes for every observation."""
    ends = np.arange(1, size + 1, dtype=np.int64)
    starts = np.maximum(0, ends - window)
    return starts, ends - starts


def _window_summary(
    valid: BoolArray,
    window: int,
    min_periods: int | None,
    nan_policy: RollingNanPolicy,
) -> tuple[IntArray, IntArray, IntArray, BoolArray]:
    """Summarize observation availability for every rolling window."""
    starts, sizes = _window_starts(valid.size, window)
    invalid_counts = _window_sums((~valid).astype(np.float64), starts).astype(np.int64)
    span = window if min_periods is None else min_periods
    if nan_policy == "propagate":
        eligible = (sizes >= span) & (invalid_counts == 0)
        counts = sizes
    else:
        counts = sizes - invalid_counts
        required = 1 if min_periods is None else min_periods
        eligible = (sizes >= span) & (counts >= required)
    return starts, sizes, counts, eligible


def _window_growth(values: FloatArray, selected: BoolArray, starts: IntArray) -> FloatArray:
    """Return per-window products of ``1 + values`` over selected positions.

    Log-prefix sums keep this O(n) for any window.  Zero factors and the
    parity of negative factors are tracked with count prefixes so the
    result matches a direct product, including its sign; logs accumulate
    ``log|factor|`` over non-zero factors so the prefixes stay finite.
    """
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    factors = 1.0 + values
    positive = selected & (factors > 0.0)
    negative = selected & (factors < 0.0)
    logs = np.zeros(values.size, dtype=np.float64)
    logs[positive] = np.log1p(values[positive])
    logs[negative] = np.log(-factors[negative])
    with np.errstate(over="ignore", invalid="ignore"):
        growth = np.exp(_window_sums(logs, starts))
    zero_counts = _window_sums((selected & (factors == 0.0)).astype(np.float64), starts)
    negative_counts = _window_sums((selected & (factors < 0.0)).astype(np.float64), starts)
    has_zero = zero_counts > 0
    growth[has_zero] = 0.0
    odd_negative = ((negative_counts % 2.0) == 1.0) & ~has_zero
    growth[odd_negative] = -growth[odd_negative]
    return growth


def _mean_of(values: FloatArray, valid: BoolArray) -> float:
    """Return the mean of observed values, or zero when none exist."""
    if not bool(valid.any()):
        return 0.0
    return float(np.mean(values[valid]))


def _rolling_moments(
    values: FloatArray,
    window: int,
    min_periods: int | None,
    nan_policy: RollingNanPolicy,
    ddof: int,
) -> tuple[FloatArray, FloatArray, IntArray, BoolArray]:
    """Return rolling means, sample variances, counts, and eligibility."""
    size = values.size
    if size == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.bool_),
        )
    valid = ~np.isnan(values)
    starts, _sizes, counts, eligible = _window_summary(valid, window, min_periods, nan_policy)
    mean_offset = _mean_of(values, valid)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        centered = np.where(valid, values - mean_offset, 0.0)
        totals = _window_sums(centered, starts)
        squares = _window_sums(centered * centered, starts)
        counts_float = counts.astype(np.float64)
        means = mean_offset + totals / counts_float
        denominator = counts_float - ddof
        variances = (squares - totals * totals / counts_float) / denominator
    variances = np.maximum(variances, 0.0)
    variances[~eligible | (counts <= ddof)] = np.nan
    means[~eligible] = np.nan
    return means, variances, counts, eligible


def _rolling_downside(
    values: FloatArray,
    window: int,
    min_periods: int | None,
    nan_policy: RollingNanPolicy,
    required_return: float,
) -> tuple[FloatArray, FloatArray, IntArray, BoolArray]:
    """Return rolling means and downside deviations below a threshold."""
    size = values.size
    if size == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.bool_),
        )
    valid = ~np.isnan(values)
    starts, _sizes, counts, eligible = _window_summary(valid, window, min_periods, nan_policy)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        excess = values - required_return
        totals = _window_sums(np.where(valid, excess, 0.0), starts)
        shortfalls = np.where(valid, np.minimum(excess, 0.0) ** 2, 0.0)
        squared = _window_sums(shortfalls, starts)
        counts_float = counts.astype(np.float64)
        means = totals / counts_float
        deviations = np.sqrt(squared / counts_float)
    means[~eligible] = np.nan
    deviations[~eligible] = np.nan
    return means, deviations, counts, eligible


class _PairMoments(NamedTuple):
    """Rolling means, variances, and covariance for paired observations."""

    mean_left: FloatArray
    mean_right: FloatArray
    variance_left: FloatArray
    variance_right: FloatArray
    covariance: FloatArray
    counts: IntArray
    eligible: BoolArray


def _rolling_pair_moments(
    left: FloatArray,
    right: FloatArray,
    window: int,
    min_periods: int | None,
    *,
    nan_policy: RollingNanPolicy,
    ddof: int,
) -> _PairMoments:
    """Return rolling paired moments for two equally sized samples."""
    size = left.size
    if size == 0:
        empty = np.empty(0, dtype=np.float64)
        return _PairMoments(
            empty,
            empty,
            empty,
            empty,
            empty,
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.bool_),
        )
    valid = ~np.isnan(left) & ~np.isnan(right)
    starts, _sizes, counts, eligible = _window_summary(valid, window, min_periods, nan_policy)
    left_offset = _mean_of(left, valid)
    right_offset = _mean_of(right, valid)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        x = np.where(valid, left - left_offset, 0.0)
        y = np.where(valid, right - right_offset, 0.0)
        sum_x = _window_sums(x, starts)
        sum_y = _window_sums(y, starts)
        sum_xx = _window_sums(x * x, starts)
        sum_yy = _window_sums(y * y, starts)
        sum_xy = _window_sums(x * y, starts)
        counts_float = counts.astype(np.float64)
        denominator = counts_float - ddof
        means_left = left_offset + sum_x / counts_float
        means_right = right_offset + sum_y / counts_float
        variances_left = (sum_xx - sum_x * sum_x / counts_float) / denominator
        variances_right = (sum_yy - sum_y * sum_y / counts_float) / denominator
        covariances = (sum_xy - sum_x * sum_y / counts_float) / denominator
    variances_left = np.maximum(variances_left, 0.0)
    variances_right = np.maximum(variances_right, 0.0)
    unusable = ~eligible | (counts <= ddof)
    means_left[~eligible] = np.nan
    means_right[~eligible] = np.nan
    variances_left[unusable] = np.nan
    variances_right[unusable] = np.nan
    covariances[unusable] = np.nan
    return _PairMoments(
        means_left,
        means_right,
        variances_left,
        variances_right,
        covariances,
        counts,
        eligible,
    )


def _padded_windows(values: FloatArray, window: int) -> FloatArray:
    """Return a row-per-observation view of the last ``window`` values."""
    if values.size == 0:
        return np.empty((0, window), dtype=np.float64)
    padding = np.full(window - 1, np.nan, dtype=np.float64)
    padded = np.concatenate((padding, values))
    return sliding_window_view(padded, window)


def _chunk_bounds(size: int) -> Iterator[tuple[int, int]]:
    """Yield bounded output slice bounds."""
    for start in range(0, size, _WINDOW_CHUNK):
        yield start, min(start + _WINDOW_CHUNK, size)


def _row_geometry(indices: IntArray, window: int) -> tuple[IntArray, IntArray]:
    """Return available window sizes and padding counts for row indices."""
    sizes = np.minimum(indices + 1, window)
    return sizes, window - sizes


def _row_eligibility(
    invalid_counts: IntArray,
    sizes: IntArray,
    pads: IntArray,
    *,
    window: int,
    min_periods: int | None,
    nan_policy: RollingNanPolicy,
) -> tuple[BoolArray, IntArray]:
    """Return row eligibility and observed counts for padded windows."""
    span = window if min_periods is None else min_periods
    if nan_policy == "propagate":
        eligible = (sizes >= span) & (invalid_counts == pads)
        return eligible, sizes
    counts = window - invalid_counts
    required = 1 if min_periods is None else min_periods
    return (sizes >= span) & (counts >= required), counts


def rolling_volatility(
    returns: object,
    window: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling volatility of returns.

    Args:
        returns: Per-period simple returns.
        window: Number of observations in each window.
        annualization: Periods per year used to annualize the deviation.
        annualize: Scale by ``sqrt(annualization)`` when true.
        ddof: Delta degrees of freedom for the sample standard deviation.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; leading entries and windows
        without enough observations are ``nan``.

    Raises:
        ValueError: If ``window``, ``min_periods``, ``ddof``,
            ``annualization``, or ``nan_policy`` is invalid.
    """
    values = _as_values(returns)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    degrees = _check_ddof(ddof)
    _means, variances, _counts, _eligible = _rolling_moments(
        values, window_value, minimum, policy, degrees
    )
    with np.errstate(invalid="ignore"):
        result = np.sqrt(variances)
    if annualize:
        result = result * float(np.sqrt(scale))
    return result


def rolling_sharpe(
    returns: object,
    window: int,
    *,
    rf: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate a rolling Sharpe ratio.

    The score is the mean excess return over its sample standard deviation,
    optionally multiplied by ``sqrt(annualization)``.  A zero-dispersion
    window yields ``nan``.

    Args:
        returns: Per-period simple returns.
        window: Number of observations in each window.
        rf: Annualized scalar risk-free rate or a per-period rate series.
        annualization: Periods per year used for ``rf`` and scaling.
        annualize: Multiply the ratio by ``sqrt(annualization)`` when true.
        ddof: Delta degrees of freedom for the standard deviation.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``.

    Raises:
        ValueError: If an option is invalid or a scalar ``rf`` is incompatible
            with ``annualization``.
    """
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    degrees = _check_ddof(ddof)
    excess = excess_returns(returns, rf, annualization=scale)
    means, variances, _counts, _eligible = _rolling_moments(
        excess, window_value, minimum, policy, degrees
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        result = means / np.sqrt(variances)
    result[variances == 0.0] = np.nan
    if annualize:
        result = result * float(np.sqrt(scale))
    return result


def rolling_sortino(
    returns: object,
    window: int,
    *,
    required_return: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate a rolling Sortino ratio.

    The numerator is the mean excess return above ``required_return`` and the
    denominator is the root-mean-square shortfall below it.  A zero downside
    deviation yields ``nan``.

    Args:
        returns: Per-period simple returns.
        window: Number of observations in each window.
        required_return: Per-period minimum acceptable return.
        annualization: Periods per year used to annualize the ratio.
        annualize: Multiply the ratio by ``sqrt(annualization)`` when true.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``.

    Raises:
        ValueError: If an option is invalid.
    """
    values = _as_values(returns)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    threshold = _as_finite_scalar(required_return, name="required_return")
    means, deviations, _counts, _eligible = _rolling_downside(
        values, window_value, minimum, policy, threshold
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        result = means / deviations
    result[deviations == 0.0] = np.nan
    if annualize:
        result = result * float(np.sqrt(scale))
    return result


def rolling_downside_risk(
    returns: object,
    window: int,
    *,
    required_return: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling downside deviation below a threshold.

    Only shortfalls below ``required_return`` contribute squared deviation,
    while every observed return takes part in the mean.

    Args:
        returns: Per-period simple returns.
        window: Number of observations in each window.
        required_return: Per-period minimum acceptable return.
        annualization: Periods per year used to annualize the deviation.
        annualize: Multiply by ``sqrt(annualization)`` when true.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``.

    Raises:
        ValueError: If an option is invalid.
    """
    values = _as_values(returns)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    threshold = _as_finite_scalar(required_return, name="required_return")
    _means, deviations, _counts, _eligible = _rolling_downside(
        values, window_value, minimum, policy, threshold
    )
    if annualize:
        deviations = deviations * float(np.sqrt(scale))
    return deviations


def rolling_excess_sharpe(
    returns: object,
    benchmark: object,
    window: int,
    *,
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate a rolling excess Sharpe ratio against a benchmark.

    The excess Sharpe is the per-period mean active return over its sample
    standard deviation; it is not annualized. Zero dispersion yields ``nan``.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        ddof: Delta degrees of freedom for the standard deviation.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    degrees = _check_ddof(ddof)
    active = left - right
    means, variances, _counts, _eligible = _rolling_moments(
        active, window_value, minimum, policy, degrees
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        result = means / np.sqrt(variances)
    result[variances == 0.0] = np.nan
    return result


def _rolling_alpha_beta_arrays(
    left: FloatArray,
    right: FloatArray,
    window: int,
    minimum: int | None,
    policy: RollingNanPolicy,
    *,
    risk_free: float,
    annualization: float,
    ddof: int,
    alpha_basis: RollingAlphaBasis,
) -> tuple[FloatArray, FloatArray]:
    """Return rolling alpha and beta arrays from validated inputs."""
    moments = _rolling_pair_moments(left, right, window, minimum, nan_policy=policy, ddof=ddof)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        beta = moments.covariance / moments.variance_right
        active = (moments.mean_left - risk_free) - beta * (moments.mean_right - risk_free)
        if alpha_basis == "geometric":
            alpha = np.power(1.0 + active, annualization) - 1.0
        else:
            alpha = active * annualization
    usable = (
        moments.eligible
        & (moments.counts > ddof)
        & (moments.variance_right > 0.0)
        & np.isfinite(beta)
    )
    beta = np.where(usable, beta, np.nan)
    alpha = np.where(usable & np.isfinite(alpha), alpha, np.nan)
    return alpha, beta


def rolling_beta(
    returns: object,
    benchmark: object,
    window: int,
    *,
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling benchmark beta.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        ddof: Delta degrees of freedom for the covariance and variance.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; constant benchmark windows
        yield ``nan``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    degrees = _check_ddof(ddof)
    _alpha, beta = _rolling_alpha_beta_arrays(
        left,
        right,
        window_value,
        minimum,
        policy,
        risk_free=0.0,
        annualization=_DEFAULT_ANNUALIZATION,
        ddof=degrees,
        alpha_basis="geometric",
    )
    return beta


def rolling_alpha(
    returns: object,
    benchmark: object,
    window: int,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 1,
    alpha_basis: str = "geometric",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling annualized benchmark alpha.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` compounds the mean active return;
            ``"arithmetic"`` annualizes the mean excess return.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; undefined windows are
        ``nan``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    degrees = _check_ddof(ddof)
    basis = _as_alpha_basis(alpha_basis)
    rate = _as_finite_scalar(risk_free, name="risk_free")
    alpha, _beta = _rolling_alpha_beta_arrays(
        left,
        right,
        window_value,
        minimum,
        policy,
        risk_free=rate,
        annualization=scale,
        ddof=degrees,
        alpha_basis=basis,
    )
    return alpha


def rolling_alpha_beta(
    returns: object,
    benchmark: object,
    window: int,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 1,
    alpha_basis: str = "geometric",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Calculate rolling annualized alpha and beta together.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` or ``"arithmetic"`` compounding.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A pair ``(alpha, beta)`` of float64 arrays aligned with ``returns``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    degrees = _check_ddof(ddof)
    basis = _as_alpha_basis(alpha_basis)
    rate = _as_finite_scalar(risk_free, name="risk_free")
    return _rolling_alpha_beta_arrays(
        left,
        right,
        window_value,
        minimum,
        policy,
        risk_free=rate,
        annualization=scale,
        ddof=degrees,
        alpha_basis=basis,
    )


def _capture_ratio(
    left: FloatArray,
    right: FloatArray,
    *,
    mask: BoolArray,
    starts: IntArray,
    eligible: BoolArray,
    annualization: float,
) -> FloatArray:
    """Return capture ratios over masked positions for eligible windows."""
    growth_left = _window_growth(left, mask, starts)
    growth_right = _window_growth(right, mask, starts)
    selected = _window_sums(mask.astype(np.float64), starts)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        exponent = annualization / selected
        ratio = (np.power(growth_left, exponent) - 1.0) / (np.power(growth_right, exponent) - 1.0)
    return np.where(eligible & (selected > 0), ratio, np.nan)


def _rolling_capture(
    left: FloatArray,
    right: FloatArray,
    window: int,
    minimum: int | None,
    policy: RollingNanPolicy,
    *,
    annualization: float,
    sign: int,
) -> FloatArray:
    """Return a rolling capture ratio over a benchmark-conditioned subset."""
    if left.size == 0:
        return np.empty(0, dtype=np.float64)
    valid = ~np.isnan(left) & ~np.isnan(right)
    starts, _sizes, _counts, eligible = _window_summary(valid, window, minimum, policy)
    if sign > 0:
        mask = valid & (right >= 0.0)
    elif sign < 0:
        mask = valid & (right < 0.0)
    else:
        mask = valid
    return _capture_ratio(
        left, right, mask=mask, starts=starts, eligible=eligible, annualization=annualization
    )


def rolling_capture(
    returns: object,
    benchmark: object,
    window: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate a rolling annualized capture ratio.

    Both series are compounded over paired observations and annualized with
    ``annualization / periods`` before the ratio is taken.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        annualization: Periods per year used to annualize both series.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    return _rolling_capture(
        left,
        right,
        window_value,
        minimum,
        policy,
        annualization=scale,
        sign=0,
    )


def rolling_up_capture(
    returns: object,
    benchmark: object,
    window: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling capture over non-negative benchmark periods.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        annualization: Periods per year used to annualize both series.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; windows without a
        non-negative benchmark observation are ``nan``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    return _rolling_capture(
        left,
        right,
        window_value,
        minimum,
        policy,
        annualization=scale,
        sign=1,
    )


def rolling_down_capture(
    returns: object,
    benchmark: object,
    window: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling capture over negative benchmark periods.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        annualization: Periods per year used to annualize both series.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; windows without a negative
        benchmark observation are ``nan``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    return _rolling_capture(
        left,
        right,
        window_value,
        minimum,
        policy,
        annualization=scale,
        sign=-1,
    )


def rolling_up_down_capture(
    returns: object,
    benchmark: object,
    window: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate the rolling ratio of up-market to down-market capture.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        annualization: Periods per year used to annualize both series.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; either leg being undefined
        yields ``nan``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    if left.size == 0:
        return np.empty(0, dtype=np.float64)
    valid = ~np.isnan(left) & ~np.isnan(right)
    starts, _sizes, _counts, eligible = _window_summary(valid, window_value, minimum, policy)
    up = _capture_ratio(
        left,
        right,
        mask=valid & (right >= 0.0),
        starts=starts,
        eligible=eligible,
        annualization=scale,
    )
    down = _capture_ratio(
        left,
        right,
        mask=valid & (right < 0.0),
        starts=starts,
        eligible=eligible,
        annualization=scale,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return up / down


def _rolling_max_drawdown_numba(
    backend: Any,
    values: FloatArray,
    window: int,
    *,
    kernel: str,
    kind: str,
) -> FloatArray:
    """Run a rolling max-drawdown kernel, masking windows containing NaNs.

    The kernels assume finite input.  NaNs are replaced by a neutral value
    (0.0 returns / 1.0 prices) that cannot affect windows not containing
    them; windows containing a NaN are then set to NaN, matching the
    propagate policy this dispatch is restricted to.
    """
    kernel_fn = getattr(backend, kernel)
    missing = np.isnan(values)
    if not bool(missing.any()):
        result = kernel_fn(values, window)
    else:
        fill = 0.0 if kind == "returns" else 1.0
        cleaned = np.where(missing, fill, values)
        result = kernel_fn(cleaned, window)
        starts, _sizes = _window_starts(values.size, window)
        nan_counts = _window_sums(missing.astype(np.float64), starts)
        result[nan_counts > 0] = np.nan
    _numba_compiled_kernels().add(kernel)
    return result


def rolling_max_drawdown(
    returns_or_prices: object,
    window: int,
    *,
    kind: str = "returns",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate a rolling maximum drawdown.

    Returns input is compounded from a unit baseline in every window. Prices
    input uses the running peak within the window.

    Args:
        returns_or_prices: Per-period simple returns or price levels.
        window: Number of observations in each window.
        kind: ``"returns"`` or ``"prices"``.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array of maximum drawdowns (at or below zero), aligned with
        the input.

    Raises:
        ValueError: If ``window``, ``kind``, ``nan_policy``, or
            ``min_periods`` is invalid.
    """
    values = _as_values(returns_or_prices)
    series_kind = as_kind(kind)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    result = np.full(values.size, np.nan, dtype=np.float64)
    if values.size == 0:
        return result
    kernel = (
        "rolling_max_drawdown_returns"
        if series_kind == "returns"
        else "rolling_max_drawdown_prices"
    )
    if _numba_eligible(values.size, window_value, minimum, policy, kernel):
        backend = _numba_backend()
        if backend is not None:
            return _rolling_max_drawdown_numba(
                backend, values, window_value, kernel=kernel, kind=series_kind
            )
    rows = _padded_windows(values, window_value)
    for start, stop in _chunk_bounds(values.size):
        indices = np.arange(start, stop, dtype=np.int64)
        sizes, pads = _row_geometry(indices, window_value)
        chunk = rows[start:stop]
        invalid_counts = np.isnan(chunk).sum(axis=1).astype(np.int64)
        eligible, counts = _row_eligibility(
            invalid_counts,
            sizes,
            pads,
            window=window_value,
            min_periods=minimum,
            nan_policy=policy,
        )
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            if series_kind == "returns":
                paths = np.cumprod(np.where(np.isnan(chunk), 1.0, 1.0 + chunk), axis=1)
                anchored = np.concatenate(
                    (np.ones((paths.shape[0], 1), dtype=np.float64), paths), axis=1
                )
                peaks = np.maximum.accumulate(anchored, axis=1)
                drawdowns = anchored / peaks - 1.0
                worst = drawdowns.min(axis=1)
            else:
                peaks = np.fmax.accumulate(chunk, axis=1)
                drawdowns = chunk / peaks - 1.0
                worst = np.where(np.isnan(drawdowns), np.inf, drawdowns).min(axis=1)
        result[start:stop] = np.where(eligible & (counts > 0), worst, np.nan)
    return result


def rolling_cagr(
    returns: object,
    window: int,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate rolling compound annual growth rate from returns.

    Each window is compounded and annualized with ``annualization / periods``
    where ``periods`` counts the observations retained by the missing-value
    policy.

    Args:
        returns: Per-period simple returns.
        window: Number of observations in each window.
        annualization: Periods per year.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``.

    Raises:
        ValueError: If an option is invalid.
    """
    values = _as_values(returns)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    scale = _check_annualization(annualization)
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    valid = ~np.isnan(values)
    starts, _sizes, counts, eligible = _window_summary(valid, window_value, minimum, policy)
    growth = _window_growth(values, valid, starts)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        cagr = np.power(growth, scale / counts.astype(np.float64)) - 1.0
    return np.where(eligible & (counts > 0), cagr, np.nan)


def rolling_correlation(
    returns: object,
    benchmark: object,
    window: int,
    *,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Calculate a rolling Pearson correlation with a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        window: Number of observations in each window.
        nan_policy: ``"propagate"`` or ``"omit"``.
        min_periods: Minimum observations required in a window; defaults to
            ``window``.

    Returns:
        A float64 array aligned with ``returns``; windows with fewer than two
        paired observations or zero dispersion are ``nan``.

    Raises:
        ValueError: If the inputs differ in length or an option is invalid.
    """
    left, right = _as_pair(returns, benchmark)
    window_value = _check_window(window)
    minimum = _check_min_periods(min_periods, window_value)
    policy = _as_nan_policy(nan_policy)
    moments = _rolling_pair_moments(left, right, window_value, minimum, nan_policy=policy, ddof=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        denominator = np.sqrt(moments.variance_left * moments.variance_right)
        correlation = moments.covariance / denominator
    usable = (
        moments.eligible
        & (moments.counts >= _MIN_PAIR_OBSERVATIONS)
        & (moments.variance_left > 0.0)
        & (moments.variance_right > 0.0)
    )
    correlation = np.where(usable, correlation, np.nan)
    return np.clip(correlation, -1.0, 1.0)
