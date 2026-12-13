"""Legacy empyrical-compatible GPD estimator (pre-POT core algorithm).

Preserved byte-for-byte for empyrical adapter parity: an absolute loss
threshold starting at 0.2 is repeatedly halved, a GPD is fit to the raw loss
levels at or beyond it (losing periods only), and the first fit with
positive shape and VaR is accepted.  The official core estimator
(``metriq.core.gpd``) implements textbook peaks-over-threshold instead; this
module exists solely so the empyrical adapter keeps matching upstream
empyrical 0.7.3 numbers.  It reuses the core MLE/Nelder-Mead machinery.
"""

from __future__ import annotations

import numpy as np

from metriq.core.gpd import _fit_tail, _gpd_es, _gpd_var
from metriq.core.types import FloatArray, as_float64_1d

_N_ESTIMATES = 5
_MIN_OBSERVATIONS = 3
_DEFAULT_THRESHOLD = 0.2
_MINIMUM_THRESHOLD = 1e-9


def gpd_risk_estimates(returns: object, var_p: float = 0.01) -> FloatArray:
    """Return the legacy empyrical GPD estimates ``(threshold, scale, shape, var, es)``."""
    values = as_float64_1d(
        returns,
        name="returns",
        allow_empty=True,
        allow_all_nan=True,
    )
    if values.size < _MIN_OBSERVATIONS:
        return np.zeros(_N_ESTIMATES, dtype=np.float64)
    return _legacy_gpd_risk_estimates(values, var_p)


def _legacy_gpd_risk_estimates(returns: FloatArray, var_p: float) -> FloatArray:
    """Run the legacy absolute-threshold search on a validated array.

    Thresholds are the exact halvings ``0.2 / 2**k`` while above ``1e-9``
    (28 values), matching the original search; ``np.ldexp`` keeps adapter
    modules formula-free while producing identical binary scalings.
    """
    losses = -returns
    losses = losses[losses > 0.0]
    for threshold in np.ldexp(_DEFAULT_THRESHOLD, -np.arange(28)):
        tail = losses[losses >= threshold]
        params = _fit_tail(tail)
        if params is not None:
            scale, shape = float(params[0]), float(params[1])
            var_estimate = _gpd_var(
                float(threshold),
                scale=scale,
                shape=shape,
                probability=var_p,
                total_n=losses.size,
                exceedance_n=tail.size,
            )
            if shape > 0.0 and var_estimate > 0.0:
                es_estimate = _gpd_es(var_estimate, float(threshold), scale, shape)
                return np.array(
                    [threshold, scale, shape, var_estimate, es_estimate],
                    dtype=np.float64,
                )
    return np.zeros(_N_ESTIMATES, dtype=np.float64)
