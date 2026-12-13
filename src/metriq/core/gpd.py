"""Generalized Pareto tail risk estimates (peaks-over-threshold).

The estimator is the textbook POT method: losses (negated returns) are
thresholded at their 95th percentile, a generalized Pareto distribution is
fit by maximum likelihood to the exceedances over that threshold, and VaR/ES
are extrapolated from the fitted tail.  The two-parameter MLE uses a small
Nelder-Mead implementation, so scipy is not a dependency.  Samples with
fewer than three observations, fewer than ten exceedances, or a failed fit
return the all-zeros sentinel.  (The historical empyrical-compatible
estimator lives in ``metriq.adapters.empyrical._gpd_legacy``.)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from metriq.core.types import FloatArray, as_float64_1d

type Objective = Callable[[FloatArray], float]

_N_ESTIMATES = 5
_MIN_OBSERVATIONS = 3
_POT_QUANTILE = 0.95
_MIN_EXCEEDANCES = 10
_INITIAL_PARAMS = np.array([1.0, 1.0], dtype=np.float64)
_INITIAL_SHAPE = 0.1
_LOG_LIKELIHOOD_FLOOR = -np.finfo(np.float64).max
_NONZERO_SIMPLEX_STEP = 0.05
_ZERO_SIMPLEX_STEP = 0.00025
_NELDER_MEAD_MAX_ITERATIONS_PER_PARAM = 200
_NELDER_MEAD_X_TOLERANCE = 1e-4
_NELDER_MEAD_F_TOLERANCE = 1e-4
_REFLECTION_COEFFICIENT = 1.0
_EXPANSION_COEFFICIENT = 2.0
_CONTRACTION_COEFFICIENT = 0.5
_SHRINK_COEFFICIENT = 0.5


def gpd_risk_estimates(returns: object, var_p: float = 0.01) -> FloatArray:
    """Estimate VaR and ES from the upper tail of a loss distribution.

    Args:
        returns: 1D array-like of simple period returns. Missing values are
            ignored. Samples with fewer than three observations, or with
            fewer than ten exceedances over the 95th-percentile loss
            threshold, return zeros.
        var_p: Scalar tail probability used for the VaR and ES estimates.

    Returns:
        A length-5 float array ``(threshold, scale, shape, var, es)`` where
        ``threshold`` is the 95th percentile of losses.  The array is all
        zeros when the sample is too short, has too few exceedances, or no
        fit converges.  ``es`` is ``inf`` when the fitted shape is at least
        one.

    Raises:
        ValueError: If ``returns`` is not 1D or ``var_p`` is outside (0, 1).
        TypeError: If ``returns`` has a non-numeric dtype.
    """
    if not 0.0 < var_p < 1.0:
        msg = f"var_p must be strictly between 0 and 1, got {var_p!r}"
        raise ValueError(msg)
    values = as_float64_1d(
        returns,
        name="returns",
        allow_empty=True,
        allow_all_nan=True,
    )
    if values.size < _MIN_OBSERVATIONS:
        return np.zeros(_N_ESTIMATES, dtype=np.float64)
    return _gpd_risk_estimates(values, var_p)


def gpd_risk_estimates_aligned(returns: object, var_p: float = 0.01) -> FloatArray:
    """Estimate GPD tail risk without a short-sample guard.

    This entry point skips the short-sample pre-check for callers that have
    already aligned the return series. It applies the same fit as
    :func:`gpd_risk_estimates`; samples shorter than three observations yield
    zeros here as well.

    Args:
        returns: 1D array-like of simple period returns.
        var_p: Scalar tail probability used for the VaR and ES estimates.

    Returns:
        A length-5 float array ``(threshold, scale, shape, var, es)``.

    Raises:
        ValueError: If ``returns`` is not 1D.
        TypeError: If ``returns`` has a non-numeric dtype.
    """
    return gpd_risk_estimates(returns, var_p)


def _gpd_risk_estimates(returns: FloatArray, var_p: float) -> FloatArray:
    """Run the peaks-over-threshold fit for an already validated array."""
    losses = -returns[~np.isnan(returns)]
    threshold = float(np.quantile(losses, _POT_QUANTILE))
    exceedances = losses[losses > threshold] - threshold
    if exceedances.size >= _MIN_EXCEEDANCES:
        params = _fit_exceedances(exceedances)
        if params is not None:
            scale, shape = float(params[0]), float(params[1])
            var_estimate = _gpd_var(
                threshold,
                scale=scale,
                shape=shape,
                probability=var_p,
                total_n=losses.size,
                exceedance_n=exceedances.size,
            )
            es_estimate = _gpd_es(var_estimate, threshold, scale, shape)
            return np.array(
                [threshold, scale, shape, var_estimate, es_estimate],
                dtype=np.float64,
            )
    return np.zeros(_N_ESTIMATES, dtype=np.float64)


def _fit_exceedances(exceedances: FloatArray) -> FloatArray | None:
    """Fit scale and shape to POT exceedances, or return ``None``."""
    objective = lambda params: _gpd_negative_loglikelihood(params, exceedances)  # noqa: E731
    x0 = np.array([float(np.mean(exceedances)), _INITIAL_SHAPE], dtype=np.float64)
    params, converged = _nelder_mead(objective, x0)
    return params if converged else None


def _fit_tail(tail: FloatArray) -> FloatArray | None:
    """Fit scale and shape to the exceedances, or return ``None``."""
    if tail.size == 0:
        return None
    objective = lambda params: _gpd_negative_loglikelihood(params, tail)  # noqa: E731
    params, converged = _nelder_mead(objective, _INITIAL_PARAMS)
    return params if converged else None


def _gpd_negative_loglikelihood(params: FloatArray, tail: FloatArray) -> float:
    """Return the negated GPD log-likelihood for ``params``."""
    if params[1] != 0.0:
        return -_gpd_loglikelihood_scale_and_shape(params[0], params[1], tail)
    return -_gpd_loglikelihood_scale_only(params[0], tail)


def _gpd_loglikelihood_scale_and_shape(
    scale: float,
    shape: float,
    tail: FloatArray,
) -> float:
    """GPD log-likelihood with a non-zero shape parameter."""
    if scale == 0.0:
        return _LOG_LIKELIHOOD_FLOOR
    shape_fraction = shape / scale
    if shape != 0.0 and shape_fraction >= 0.0 and scale >= 0.0:
        n_obs = tail.size
        log_terms = np.log((shape_fraction * tail) + 1.0)
        return float(-n_obs * np.log(scale) - ((1.0 / shape) + 1.0) * log_terms.sum())
    return _LOG_LIKELIHOOD_FLOOR


def _gpd_loglikelihood_scale_only(scale: float, tail: FloatArray) -> float:
    """GPD log-likelihood for an exponential (zero-shape) tail."""
    if scale < 0.0:
        return _LOG_LIKELIHOOD_FLOOR
    n_obs = tail.size
    return float(-n_obs * np.log(scale) - tail.sum() / scale)


def _gpd_var(
    threshold: float,
    *,
    scale: float,
    shape: float,
    probability: float,
    total_n: int,
    exceedance_n: int,
) -> float:
    """VaR implied by the fitted GPD tail."""
    if exceedance_n <= 0:
        return 0.0
    if shape == 0.0:
        return float(threshold - scale * np.log(probability * total_n / exceedance_n))
    param_ratio = scale / shape
    prob_ratio = (total_n / exceedance_n) * probability
    return float(threshold + param_ratio * (prob_ratio ** (-shape) - 1.0))


def _gpd_es(
    var_estimate: float,
    threshold: float,
    scale: float,
    shape: float,
) -> float:
    """Expected shortfall implied by the fitted GPD tail."""
    if shape >= 1.0:
        return float("inf")
    var_ratio = var_estimate / (1.0 - shape)
    param_ratio = (scale - (shape * threshold)) / (1.0 - shape)
    return float(var_ratio + param_ratio)


def _nelder_mead(objective: Objective, x0: FloatArray) -> tuple[FloatArray, bool]:
    """Minimize ``objective`` with scipy-compatible Nelder-Mead defaults.

    Args:
        objective: Function of a parameter vector returning a scalar.
        x0: Initial parameter vector.

    Returns:
        ``(best_params, converged)``.  ``converged`` is false when the maximum
        iteration count is reached before the simplex and function-value
        tolerances are both satisfied.
    """
    n_params = x0.size
    simplex = _initial_simplex(x0)
    values = np.empty(n_params + 1, dtype=np.float64)
    for index in range(n_params + 1):
        values[index] = objective(simplex[index])
    order = np.argsort(values)
    simplex = simplex[order]
    values = values[order]
    max_iterations = _NELDER_MEAD_MAX_ITERATIONS_PER_PARAM * n_params
    for _ in range(max_iterations):
        if _simplex_converged(simplex, values):
            return simplex[0].copy(), True
        simplex, values = _nelder_mead_step(simplex, values, objective)
    return simplex[0].copy(), False


def _initial_simplex(x0: FloatArray) -> FloatArray:
    """Build scipy's default initial simplex around ``x0``."""
    n_params = x0.size
    simplex = np.empty((n_params + 1, n_params), dtype=np.float64)
    simplex[0] = x0
    for index in range(n_params):
        point = np.array(x0, dtype=np.float64, copy=True)
        if point[index] != 0.0:
            point[index] = (1.0 + _NONZERO_SIMPLEX_STEP) * point[index]
        else:
            point[index] = _ZERO_SIMPLEX_STEP
        simplex[index + 1] = point
    return simplex


def _simplex_converged(simplex: FloatArray, values: FloatArray) -> bool:
    """Return whether scipy's parameter and function tolerances are met."""
    param_spread = float(np.max(np.abs(simplex[1:] - simplex[0])))
    value_spread = float(np.max(np.abs(values[1:] - values[0])))
    return param_spread <= _NELDER_MEAD_X_TOLERANCE and value_spread <= _NELDER_MEAD_F_TOLERANCE


def _nelder_mead_step(
    simplex: FloatArray,
    values: FloatArray,
    objective: Objective,
) -> tuple[FloatArray, FloatArray]:
    """Perform one reflection/expansion/contraction step and re-sort."""
    n_params = simplex.shape[1]
    centroid = np.add.reduce(simplex[:-1], axis=0) / n_params
    reflected = centroid + _REFLECTION_COEFFICIENT * (centroid - simplex[-1])
    reflected_value = objective(reflected)
    updated_simplex = simplex.copy()
    updated_values = values.copy()
    if reflected_value < values[0]:
        expanded = centroid + _REFLECTION_COEFFICIENT * _EXPANSION_COEFFICIENT * (
            centroid - simplex[-1]
        )
        expanded_value = objective(expanded)
        if expanded_value < reflected_value:
            updated_simplex[-1] = expanded
            updated_values[-1] = expanded_value
        else:
            updated_simplex[-1] = reflected
            updated_values[-1] = reflected_value
    elif reflected_value < values[-2]:
        updated_simplex[-1] = reflected
        updated_values[-1] = reflected_value
    else:
        updated_simplex, updated_values = _contract(
            simplex,
            values,
            centroid=centroid,
            reflected=reflected,
            reflected_value=reflected_value,
            objective=objective,
        )
    order = np.argsort(updated_values)
    return updated_simplex[order], updated_values[order]


def _contract(
    simplex: FloatArray,
    values: FloatArray,
    *,
    centroid: FloatArray,
    reflected: FloatArray,
    reflected_value: float,
    objective: Objective,
) -> tuple[FloatArray, FloatArray]:
    """Contract or shrink the simplex after a failed reflection."""
    n_params = simplex.shape[1]
    if reflected_value < values[-1]:
        contracted = centroid + _CONTRACTION_COEFFICIENT * (reflected - centroid)
        contracted_value = objective(contracted)
        if contracted_value <= reflected_value:
            simplex[-1] = contracted
            values[-1] = contracted_value
            return simplex, values
    else:
        contracted = centroid + _CONTRACTION_COEFFICIENT * (simplex[-1] - centroid)
        contracted_value = objective(contracted)
        if contracted_value < values[-1]:
            simplex[-1] = contracted
            values[-1] = contracted_value
            return simplex, values
    for index in range(1, n_params + 1):
        simplex[index] = simplex[0] + _SHRINK_COEFFICIENT * (simplex[index] - simplex[0])
        values[index] = objective(simplex[index])
    return simplex, values
