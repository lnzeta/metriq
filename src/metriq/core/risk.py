"""Risk measures with optional observation weights.

Observation weights are relative, finite, and nonnegative; they are
normalized over the observations that enter a calculation. Missing returns
and zero-weight observations are dropped, and a metric is ``nan`` when no
positive weight remains. The implementation depends on NumPy only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import numpy as np

from metriq.core.types import FloatArray, as_scalar_float

type ScalarMetric = Callable[[FloatArray, FloatArray | None], float]

_ENTROPIC_BETA = 0.95
_EVAR_MAX_LOG_INVERSE_TEMPERATURE = 700.0
_EVAR_MAX_ITERATIONS = 200
_EVAR_TOLERANCE = 1e-12
_ROOT_TOLERANCE = 1e-14
_MIN_GINI_OBSERVATIONS = 2


def _as_values(values: object) -> FloatArray:
    """Validate a return or drawdown sample with any number of NaNs.

    Args:
        values: One- or two-dimensional numeric input.

    Returns:
        A C-contiguous float64 array with the same shape.

    Raises:
        TypeError: If the dtype is not integer or floating point.
        ValueError: If the input is not 1D or 2D or contains infinity.
    """
    if isinstance(values, np.ma.MaskedArray):
        msg = "values must be a plain numpy array, got MaskedArray"
        raise TypeError(msg)
    array = np.asarray(values)
    if array.ndim not in (1, 2):
        msg = f"values must be 1D or 2D, got shape {array.shape}"
        raise ValueError(msg)
    if array.dtype.kind not in "iuf":
        msg = f"values must be integer or floating dtype, got {array.dtype}"
        raise TypeError(msg)
    result = np.ascontiguousarray(array, dtype=np.float64)
    if np.isinf(result).any():
        msg = "values must not contain infinity"
        raise ValueError(msg)
    return result


def _as_confidence(beta: float) -> float:
    """Validate a confidence level inside the closed unit interval.

    Args:
        beta: Confidence level.

    Returns:
        The confidence level as a float.

    Raises:
        ValueError: If the level is not finite or lies outside ``[0, 1]``.
    """
    value = as_scalar_float(beta, name="beta")
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        msg = f"beta must be finite and between 0 and 1, got {value!r}"
        raise ValueError(msg)
    return value


def _as_positive(theta: float) -> float:
    """Validate a strictly positive risk-aversion parameter.

    Args:
        theta: Risk aversion.

    Returns:
        The risk aversion as a float.

    Raises:
        ValueError: If the parameter is not finite or not strictly positive.
    """
    value = float(theta)
    if not math.isfinite(value) or value <= 0.0:
        msg = f"theta must be finite and strictly positive, got {value!r}"
        raise ValueError(msg)
    return value


def validate_sample_weight(weights: object | None, n_obs: int) -> FloatArray | None:
    """Validate and normalize observation weights.

    Args:
        weights: One weight per observation, or ``None`` for equal weights.
        n_obs: Expected number of observations.

    Returns:
        A normalized float64 vector, or ``None`` when no weights were supplied.
        An all-zero vector is returned unchanged (it cannot be normalized), so
        callers can report a ``nan`` result when no positive weight remains.

    Raises:
        TypeError: If the weights have a non-numeric dtype.
        ValueError: If the weights are not 1D, have the wrong length, are not
            finite, or are negative.
    """
    if weights is None:
        return None
    array = np.asarray(weights)
    if array.ndim != 1:
        msg = f"sample_weight must be 1D, got shape {array.shape}"
        raise ValueError(msg)
    if array.shape[0] != n_obs:
        msg = (
            "sample_weight must have the same length as the number of observations; "
            f"expected shape ({n_obs},), got {array.shape}"
        )
        raise ValueError(msg)
    if array.dtype.kind not in "iuf":
        msg = f"sample_weight must be integer or floating dtype, got {array.dtype}"
        raise TypeError(msg)
    result = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(result).all():
        msg = "sample_weight must be finite"
        raise ValueError(msg)
    if (result < 0.0).any():
        msg = "sample_weight must be nonnegative"
        raise ValueError(msg)
    if result.size == 0:
        return result
    total = result.sum()
    if total == 0.0:
        return result
    if not math.isfinite(total):
        result = result / result.max()
        total = result.sum()
    return result / total


def _prepare_1d(
    values: FloatArray,
    weights: FloatArray | None,
) -> tuple[FloatArray, FloatArray | None]:
    """Drop missing observations and zero weights, then renormalize weights.

    Args:
        values: One-dimensional sample.
        weights: Validated observation weights or ``None``.

    Returns:
        The observed values and their normalized weights, or ``None`` for equal
        weights.
    """
    observed = ~np.isnan(values)
    if weights is None:
        return values[observed], None
    observed &= weights > 0.0
    selected = values[observed]
    selected_weights = weights[observed]
    if selected_weights.size:
        selected_weights = selected_weights / selected_weights.sum()
    return selected, selected_weights


def _columnwise(
    values: FloatArray,
    weights: FloatArray | None,
    metric: ScalarMetric,
) -> float | FloatArray:
    """Apply a scalar metric to a sample or to every column of a matrix.

    Args:
        values: One- or two-dimensional sample.
        weights: Validated observation weights or ``None``.
        metric: Function taking prepared values and normalized weights.

    Returns:
        A float for 1D input, or one float per column for 2D input.
    """
    if values.ndim == 1:
        return metric(*_prepare_1d(values, weights))
    return np.array(
        [metric(*_prepare_1d(values[:, index], weights)) for index in range(values.shape[1])],
        dtype=np.float64,
    )


def _mean_1d(values: FloatArray, weights: FloatArray | None) -> float:
    """Compute an equal- or weighted mean of prepared values.

    Args:
        values: One-dimensional prepared sample.
        weights: Normalized weights or ``None``.

    Returns:
        The mean, or ``nan`` for an empty sample.
    """
    if values.size == 0:
        return math.nan
    if weights is None:
        return float(values.mean())
    return float(weights @ values)


def _log_weights(size: int, weights: FloatArray | None) -> FloatArray:
    """Return normalized log probabilities for an observation sample.

    Args:
        size: Number of observations.
        weights: Normalized positive weights or ``None`` for equal weights.

    Returns:
        A vector of log probabilities.
    """
    if weights is None:
        return np.full(size, -math.log(size), dtype=np.float64)
    return np.log(weights)


def _logsumexp(values: FloatArray) -> float:
    """Compute a stable log-sum-exp for a nonempty vector.

    Args:
        values: One-dimensional values.

    Returns:
        The logarithm of the sum of exponentials.
    """
    maximum = float(values.max())
    if not math.isfinite(maximum):
        return math.inf if maximum > 0.0 else -math.inf
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def _mad_1d(values: FloatArray, weights: FloatArray | None) -> float:
    """Compute the weighted mean absolute deviation from the weighted mean."""
    mean = _mean_1d(values, weights)
    if math.isnan(mean):
        return math.nan
    return _mean_1d(np.abs(values - mean), weights)


def _first_lower_partial_moment_1d(
    values: FloatArray,
    weights: FloatArray | None,
    *,
    threshold: float,
) -> float:
    """Compute the weighted first lower partial moment below a threshold."""
    shortfalls = np.maximum(threshold - values, 0.0)
    return _mean_1d(shortfalls, weights)


def _fourth_lower_partial_moment_1d(
    values: FloatArray,
    weights: FloatArray | None,
    *,
    threshold: float,
) -> float:
    """Compute the weighted fourth lower partial moment below a threshold."""
    shortfalls = np.maximum(threshold - values, 0.0)
    return _mean_1d(shortfalls**4, weights)


def _entropic_risk_measure_1d(
    values: FloatArray,
    weights: FloatArray | None,
    *,
    theta: float,
) -> float:
    """Compute the weighted entropic risk measure at the fixed confidence."""
    if values.size == 0:
        return math.nan
    log_weights = _log_weights(values.size, weights)
    with np.errstate(over="ignore", invalid="ignore"):
        log_mean = _logsumexp(-values / theta + log_weights)
    return float(theta * (log_mean - math.log1p(-_ENTROPIC_BETA)))


def _gini_1d(values: FloatArray) -> float:
    """Compute the Gini mean difference of one sample, ignoring NaNs."""
    observed = values[~np.isnan(values)]
    size = observed.size
    if size < _MIN_GINI_OBSERVATIONS:
        return math.nan
    order = np.sort(observed)
    positions = np.arange(1, size + 1, dtype=np.float64)
    weights = (4.0 * positions - 2.0 * (size + 1)) / (size * (size - 1))
    return float(weights @ order)


def _evar_objective(
    log_inverse_temperature: float,
    losses: FloatArray,
    log_weights: FloatArray,
    log_tail: float,
) -> tuple[float, float, float]:
    """Evaluate the standardized EVaR objective and its derivatives.

    Args:
        log_inverse_temperature: Logarithm of the positive scale ``t = 1/theta``.
        losses: Losses scaled into ``[-1, 0]`` with a maximum of zero.
        log_weights: Log probabilities aligned with ``losses``.
        log_tail: Logarithm of ``1 - beta``.

    Returns:
        The objective value, a value with the sign of its derivative, and the
        non-negative derivative of that value.
    """
    inverse_temperature = math.exp(log_inverse_temperature)
    scaled_losses = inverse_temperature * losses
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        weights = np.exp(log_weights + scaled_losses)
        total = float(weights.sum())
        log_average = math.log(total)
        tilted = weights / total
        first_moment = float(tilted @ scaled_losses)
        second_moment = float(tilted @ (scaled_losses * scaled_losses))
    objective = (log_average - log_tail) / inverse_temperature
    gradient = first_moment - log_average + log_tail
    return float(objective), gradient, second_moment - first_moment * first_moment


def _scaled_evar(
    losses: FloatArray,
    log_weights: FloatArray,
    beta: float,
) -> float:
    """Compute the EVaR of losses standardized into ``[-1, 0]``.

    Args:
        losses: Standardized losses with a maximum of zero.
        log_weights: Log probabilities aligned with ``losses``.
        beta: Confidence level strictly between zero and one.

    Returns:
        The standardized EVaR, between the weighted mean and zero.
    """
    log_tail = math.log1p(-beta)
    log_maximum_mass = _logsumexp(log_weights[losses == 0.0])
    if log_maximum_mass >= log_tail:
        return 0.0
    lower = 0.5 * math.log(-2.0 * log_tail)
    upper = 20.0
    while _evar_objective(upper, losses, log_weights, log_tail)[1] <= 0.0:
        if (log_tail - log_maximum_mass) * math.exp(-upper) <= _EVAR_TOLERANCE:
            return 0.0
        upper += 4.0
        if upper > _EVAR_MAX_LOG_INVERSE_TEMPERATURE:
            return 0.0
    lower_value, lower_gradient, _lower_curvature = _evar_objective(
        lower, losses, log_weights, log_tail
    )
    if lower_gradient >= 0.0:  # pragma: no cover - bracket invariant: gradient(lower) < 0
        return lower_value
    return _evar_stationary(lower, upper, losses, log_weights, log_tail)


def _evar_stationary(
    low: float,
    high: float,
    losses: FloatArray,
    log_weights: FloatArray,
    log_tail: float,
) -> float:
    """Return the EVaR objective at the bracketed stationary point.

    Bracket-safe Newton steps converge faster than plain bisection while
    keeping the search inside the known sign-change interval.
    """
    middle = 0.5 * (low + high)
    iterations = 0
    while True:
        value, gradient, curvature = _evar_objective(middle, losses, log_weights, log_tail)
        if gradient > 0.0:
            high = middle
        else:
            low = middle
        if (
            gradient == 0.0
            or high - low <= _ROOT_TOLERANCE * max(1.0, abs(middle))
            or iterations >= _EVAR_MAX_ITERATIONS
        ):
            return value
        iterations += 1
        candidate = middle - gradient / curvature if curvature > 0.0 else middle
        middle = candidate if low < candidate < high else 0.5 * (low + high)


def _evar_1d(
    values: FloatArray,
    weights: FloatArray | None,
    *,
    beta: float,
) -> float:
    """Compute the EVaR of one sample after NaN and weight filtering."""
    losses = -values
    if losses.size == 0:
        return math.nan
    maximum = float(losses.max())
    if beta == 0.0:
        return _mean_1d(losses, weights)
    spread = maximum - float(losses.min())
    if beta == 1.0 or spread == 0.0:
        return maximum
    standardized = (losses - maximum) / spread
    log_weights = _log_weights(standardized.size, weights)
    standardized_evar = _scaled_evar(standardized, log_weights, beta)
    return float(maximum + spread * standardized_evar + 0.0)


def _unweighted_tail(values: FloatArray, beta: float, *, conditional: bool) -> float:
    """Compute VaR or CVaR for equal weights using the empirical tail rank."""
    size = values.size
    if beta == 1.0:
        return float(-values.min())
    tail_mass = (1.0 - beta) * size
    if conditional:
        index = max(0, int(np.ceil(tail_mass) - 1))
    else:
        index = min(size - 1, int(np.floor(tail_mass + 4.0 * np.finfo(float).eps * size)))
    partitioned = np.partition(values, index)
    if conditional:
        return float(
            -np.sum(partitioned[:index]) / tail_mass
            + partitioned[index] * (index / tail_mass - 1.0)
        )
    return float(-partitioned[index])


def _weighted_tail(
    values: FloatArray,
    weights: FloatArray,
    *,
    beta: float,
    conditional: bool,
) -> float:
    """Compute weighted VaR or CVaR for a nonempty positive-weight sample."""
    if beta == 0.0:
        return float(-(weights @ values)) if conditional else float(-values.max())
    if beta == 1.0:
        return float(-values.min())
    if np.all(weights == weights[0]):
        return _unweighted_tail(values, beta, conditional=conditional)
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative = np.cumsum(ordered_weights)
    tail_mass = (1.0 - beta) * cumulative[-1]
    if not conditional:
        beta_tolerance = 0.5 * np.spacing(beta) * cumulative[-1]
        weight_tolerance = 4.0 * np.finfo(float).eps * values.size * tail_mass
        index = int(
            np.searchsorted(
                cumulative,
                tail_mass + beta_tolerance + weight_tolerance,
                side="right",
            )
        )
        return float(-ordered_values[min(index, values.size - 1)])
    index = int(np.searchsorted(cumulative, tail_mass))
    if index == 0:
        return float(-ordered_values[0])
    shortfall = ordered_weights[:index] @ ordered_values[:index]
    shortfall += ordered_values[index] * (tail_mass - cumulative[index - 1])
    return float(-shortfall / tail_mass)


def _tail_1d(
    values: FloatArray,
    weights: FloatArray | None,
    *,
    beta: float,
    conditional: bool,
) -> float:
    """Compute weighted VaR or CVaR for one prepared sample."""
    if values.size == 0:
        return math.nan
    if weights is None:
        return _unweighted_tail(values, beta, conditional=conditional)
    return _weighted_tail(values, weights, beta=beta, conditional=conditional)


def mean_absolute_deviation(
    returns: object,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the weighted mean absolute deviation from the weighted mean.

    Args:
        returns: One- or two-dimensional return sample.
        sample_weight: Optional relative observation weights.

    Returns:
        The deviation, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value.
    """
    values = _as_values(returns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(values, weights, _mad_1d)


def first_lower_partial_moment(
    returns: object,
    threshold: float = 0.0,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the weighted first lower partial moment below a threshold.

    Args:
        returns: One- or two-dimensional return sample.
        threshold: Return target that separates downside from upside.
        sample_weight: Optional relative observation weights.

    Returns:
        The first lower partial moment, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value.
    """
    values = _as_values(returns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(
        values,
        weights,
        partial(_first_lower_partial_moment_1d, threshold=float(threshold)),
    )


def fourth_lower_partial_moment(
    returns: object,
    threshold: float = 0.0,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the weighted fourth lower partial moment below a threshold.

    Args:
        returns: One- or two-dimensional return sample.
        threshold: Return target that separates downside from upside.
        sample_weight: Optional relative observation weights.

    Returns:
        The fourth lower partial moment, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value.
    """
    values = _as_values(returns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(
        values,
        weights,
        partial(_fourth_lower_partial_moment_1d, threshold=float(threshold)),
    )


def entropic_risk_measure(
    returns: object,
    theta: float = 1.0,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the weighted entropic risk measure at a fixed confidence.

    Args:
        returns: One- or two-dimensional return sample.
        theta: Strictly positive risk aversion.
        sample_weight: Optional relative observation weights.

    Returns:
        The entropic risk measure, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value, or ``theta`` is
            not strictly positive and finite.
    """
    values = _as_values(returns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(
        values,
        weights,
        partial(_entropic_risk_measure_1d, theta=_as_positive(theta)),
    )


def gini_mean_difference(returns: object) -> float | FloatArray:
    """Compute the Gini mean difference.

    Args:
        returns: One- or two-dimensional return sample.

    Returns:
        The Gini mean difference, or one value per column for 2D input. A
        column with fewer than two observations yields ``nan``.

    Raises:
        TypeError: If the input has a non-numeric dtype.
        ValueError: If the input has an invalid shape or value.
    """
    values = _as_values(returns)
    if values.ndim == 1:
        return _gini_1d(values)
    return np.array(
        [_gini_1d(values[:, index]) for index in range(values.shape[1])],
        dtype=np.float64,
    )


def evar(
    returns: object,
    beta: float = 0.95,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the entropic value at risk (EVaR).

    Args:
        returns: One- or two-dimensional return sample.
        beta: Confidence level between 0 and 1, inclusive.
        sample_weight: Optional relative observation weights.

    Returns:
        The EVaR, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value, or ``beta`` is
            outside ``[0, 1]``.
    """
    values = _as_values(returns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(values, weights, partial(_evar_1d, beta=_as_confidence(beta)))


def edar(
    drawdowns: object,
    beta: float = 0.95,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the entropic drawdown at risk (EDaR).

    Args:
        drawdowns: One- or two-dimensional nonpositive drawdown sample.
        beta: Confidence level between 0 and 1, inclusive.
        sample_weight: Optional relative observation weights.

    Returns:
        The EDaR, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value, or ``beta`` is
            outside ``[0, 1]``.
    """
    return evar(drawdowns, beta=beta, sample_weight=sample_weight)


def dar(
    drawdowns: object,
    beta: float = 0.95,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the drawdown at risk (DaR).

    Args:
        drawdowns: One- or two-dimensional nonpositive drawdown sample.
        beta: Confidence level between 0 and 1, inclusive.
        sample_weight: Optional relative observation weights.

    Returns:
        The DaR, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value, or ``beta`` is
            outside ``[0, 1]``.
    """
    values = _as_values(drawdowns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(
        values,
        weights,
        partial(_tail_1d, beta=_as_confidence(beta), conditional=False),
    )


def cdar(
    drawdowns: object,
    beta: float = 0.95,
    sample_weight: object | None = None,
) -> float | FloatArray:
    """Compute the conditional drawdown at risk (CDaR).

    Args:
        drawdowns: One- or two-dimensional nonpositive drawdown sample.
        beta: Confidence level between 0 and 1, inclusive.
        sample_weight: Optional relative observation weights.

    Returns:
        The CDaR, or one value per column for 2D input.

    Raises:
        TypeError: If an input has a non-numeric dtype.
        ValueError: If an input has an invalid shape or value, or ``beta`` is
            outside ``[0, 1]``.
    """
    values = _as_values(drawdowns)
    weights = validate_sample_weight(sample_weight, values.shape[0])
    return _columnwise(
        values,
        weights,
        partial(_tail_1d, beta=_as_confidence(beta), conditional=True),
    )
