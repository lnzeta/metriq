"""Statistical inference primitives for Sharpe ratios.

The module provides confidence intervals, a paired difference test, and the
selection-bias corrections of Bailey and Lopez de Prado.  All quantities are
computed per period internally; annualization only rescales the reported
Sharpe ratios and their standard errors by ``sqrt(annualization)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from metriq.core import metrics as _metrics
from metriq.core.types import FloatArray, as_float64_1d

_DEFAULT_ANNUALIZATION = 252.0
_MIN_DIFFERENCE_OBSERVATIONS = 24
_MIN_SHARPE_OBSERVATIONS = 2
_MIN_PSR_OBSERVATIONS = 3
_EULER_GAMMA = 0.5772156649015329
_DISPERSION_TOLERANCE = 4.0 * np.finfo(np.float64).eps
_METHODS = frozenset({"iid_normal", "hac"})
_NAN = float("nan")


@dataclass(frozen=True, slots=True)
class SharpeConfidenceInterval:
    """Annualized Sharpe ratio estimate and its normal-theory interval.

    Attributes:
        sr_an: Annualized point estimate of the Sharpe ratio.
        se_an: Annualized standard error of ``sr_an``.
        ci_lower: Lower confidence bound for the annualized Sharpe ratio.
        ci_upper: Upper confidence bound for the annualized Sharpe ratio.
        t_stat: Test statistic for the null hypothesis ``sr_an == null_sharpe``.
        p_value: Two-sided normal p-value for that null hypothesis.
        n_obs: Number of non-missing observations used.
        n_lags: Bartlett kernel lags (``0`` for the IID method).
        method: Inference method, either ``"iid_normal"`` or ``"hac"``.
    """

    sr_an: float
    se_an: float
    ci_lower: float
    ci_upper: float
    t_stat: float
    p_value: float
    n_obs: int
    n_lags: int
    method: str


@dataclass(frozen=True, slots=True)
class SharpeDifferenceTest:
    """Annualized Sharpe ratio difference between two paired samples.

    Attributes:
        difference: Annualized difference ``sr1 - sr2``.
        se: Annualized standard error of the difference from a Bartlett HAC
            estimate of the influence-series variance.
        t_stat: Difference divided by ``se``.
        p_value: Two-sided normal p-value.
        n_obs: Number of matched observations used.
        n_lags: Bartlett kernel lags.
    """

    difference: float
    se: float
    t_stat: float
    p_value: float
    n_obs: int
    n_lags: int


@dataclass(frozen=True, slots=True)
class MinimumTrackRecordLength:
    """Minimum observations needed for a Sharpe ratio to exceed a benchmark.

    Attributes:
        observations: Required number of per-period observations.
        years: ``observations`` divided by the annualization factor.
        confidence: Confidence level used for the normal quantile.
        benchmark_sharpe: Per-period benchmark Sharpe ratio.
        observed_sharpe: Per-period observed Sharpe ratio.
    """

    observations: float
    years: float
    confidence: float
    benchmark_sharpe: float
    observed_sharpe: float


def _validate_annualization(annualization: float) -> float:
    """Return a positive finite annualization factor."""
    value = float(annualization)
    if not math.isfinite(value) or value <= 0.0:
        msg = f"annualization must be positive and finite, got {annualization!r}"
        raise ValueError(msg)
    return value


def _validate_confidence(confidence: float) -> float:
    """Return a confidence level strictly between zero and one."""
    value = float(confidence)
    if not 0.0 < value < 1.0:
        msg = f"confidence must be strictly between 0 and 1, got {confidence!r}"
        raise ValueError(msg)
    return value


def _validate_lags(n_lags: int) -> int:
    """Return a non-negative integer lag count."""
    if isinstance(n_lags, (bool, np.bool_)):
        msg = f"n_lags must be a non-negative integer, got {n_lags!r}"
        raise ValueError(msg)  # noqa: TRY004
    try:
        lags = int(n_lags)
    except (TypeError, ValueError) as error:
        msg = f"n_lags must be a non-negative integer, got {n_lags!r}"
        raise ValueError(msg) from error
    if lags != n_lags or lags < 0:
        msg = f"n_lags must be a non-negative integer, got {n_lags!r}"
        raise ValueError(msg)
    return lags


def _qis_lags(n_obs: int) -> int:
    """Return the Newey-West lag truncation from the QIS rule."""
    return math.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0))


def _bartlett_hac_variance(series: FloatArray, n_lags: int) -> float:
    """Return the Bartlett-kernel variance of a mean-zero influence series."""
    count = int(series.size)
    if count < _MIN_SHARPE_OBSERVATIONS:
        return _NAN
    effective = min(n_lags, count - 1)
    gamma_zero = float(np.dot(series, series)) / count
    long_run = gamma_zero
    for lag in range(1, effective + 1):
        weight = 1.0 - lag / (effective + 1.0)
        covariance = float(np.dot(series[lag:], series[:-lag])) / count
        long_run += 2.0 * weight * covariance
    return long_run / count


def _normal_quantile(confidence: float) -> float:
    """Return the two-sided standard-normal critical value."""
    return NormalDist().inv_cdf(0.5 + 0.5 * confidence)


def _deannualize_scalar(rate: float, annualization: float) -> float:
    """Return the per-period equivalent of an annualized scalar rate."""
    return (1.0 + float(rate)) ** (1.0 / annualization) - 1.0


def _influence_series(excess: FloatArray, ratio: float, scale: float) -> FloatArray:
    """Return the Sharpe ratio influence function evaluated at each excess return."""
    standardized = (excess - float(excess.mean())) / scale
    return standardized - 0.5 * ratio * (standardized**2 - 1.0)


def _undefined_interval(n_obs: int, n_lags: int, method: str) -> SharpeConfidenceInterval:
    """Return an interval bundle whose statistics are undefined."""
    return SharpeConfidenceInterval(
        sr_an=_NAN,
        se_an=_NAN,
        ci_lower=_NAN,
        ci_upper=_NAN,
        t_stat=_NAN,
        p_value=_NAN,
        n_obs=n_obs,
        n_lags=n_lags,
        method=method,
    )


def sharpe_confidence_interval(
    returns: object,
    *,
    method: str = "iid_normal",
    confidence: float = 0.95,
    n_lags: int | None = None,
    annualization: float = _DEFAULT_ANNUALIZATION,
    risk_free: float = 0.0,
    null_sharpe: float = 0.0,
) -> SharpeConfidenceInterval:
    """Estimate a confidence interval for the annualized Sharpe ratio.

    The per-period Sharpe ratio is the mean excess return over the population
    standard deviation, matching the paired test.  The IID method uses the Lo
    (2002) asymptotic variance
    ``(1 + sr**2 / 2) / T``.  The HAC method forms the Sharpe ratio influence
    function and estimates its long-run variance with a Bartlett kernel; when
    ``n_lags`` is omitted, the QIS Newey-West rule
    ``floor(4 * (T / 100) ** (2 / 9))`` selects the truncation.

    Args:
        returns: Per-period simple returns; missing values are ignored.
        method: ``"iid_normal"`` or ``"hac"``.
        confidence: Two-sided confidence level strictly between zero and one.
        n_lags: Bartlett kernel lags for the HAC method.  ``None`` uses the QIS
            rule; the IID method records zero lags.
        annualization: Periods per year.
        risk_free: Annualized scalar risk-free rate, deannualized before use.
        null_sharpe: Annualized Sharpe ratio under the null hypothesis.

    Returns:
        The estimated interval; its statistics are NaN when fewer than two
        observations or no return dispersion leave the Sharpe ratio undefined.

    Raises:
        ValueError: If ``method``, ``confidence``, ``n_lags``, or
            ``annualization`` is invalid.
    """
    if method not in _METHODS:
        msg = f"method must be 'iid_normal' or 'hac', got {method!r}"
        raise ValueError(msg)
    level = _validate_confidence(confidence)
    annual = _validate_annualization(annualization)
    values = as_float64_1d(returns, allow_empty=True, allow_all_nan=True)
    observed = values[~np.isnan(values)]
    n_obs = int(observed.size)
    if method == "iid_normal":
        n_used_lags = 0
    elif n_lags is None:
        n_used_lags = _qis_lags(n_obs)
    else:
        n_used_lags = _validate_lags(n_lags)
    if n_obs < _MIN_SHARPE_OBSERVATIONS:
        return _undefined_interval(n_obs, n_used_lags, method)
    excess = observed - _deannualize_scalar(risk_free, annual)
    mean = float(excess.mean())
    scale = float(excess.std(ddof=0))
    if not math.isfinite(scale) or scale == 0.0:
        return _undefined_interval(n_obs, n_used_lags, method)
    ratio = mean / scale
    if method == "iid_normal":
        variance = (1.0 + 0.5 * ratio**2) / n_obs
    else:
        variance = _bartlett_hac_variance(_influence_series(excess, ratio, scale), n_used_lags)
    if not math.isfinite(variance) or variance <= 0.0:
        return _undefined_interval(n_obs, n_used_lags, method)
    root = math.sqrt(annual)
    sr_an = ratio * root
    se_an = math.sqrt(variance) * root
    critical = _normal_quantile(level)
    t_stat = (sr_an - float(null_sharpe)) / se_an
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(t_stat)))
    return SharpeConfidenceInterval(
        sr_an=sr_an,
        se_an=se_an,
        ci_lower=sr_an - critical * se_an,
        ci_upper=sr_an + critical * se_an,
        t_stat=t_stat,
        p_value=p_value,
        n_obs=n_obs,
        n_lags=n_used_lags,
        method=method,
    )


def _undefined_difference(n_obs: int, n_lags: int) -> SharpeDifferenceTest:
    """Return a difference test bundle whose statistics are undefined."""
    return SharpeDifferenceTest(
        difference=_NAN,
        se=_NAN,
        t_stat=_NAN,
        p_value=_NAN,
        n_obs=n_obs,
        n_lags=n_lags,
    )


def sharpe_difference_test(
    returns1: object,
    returns2: object,
    *,
    n_lags: int = 3,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> SharpeDifferenceTest:
    """Test whether two paired samples have equal Sharpe ratios.

    The test follows Ledoit and Wolf (2008): population moments (``ddof=0``)
    define each Sharpe ratio and its influence function, the difference of the
    influence series is given a Bartlett HAC variance, and the resulting
    statistic is referred to the standard normal distribution.

    Args:
        returns1: First per-period simple return sample.
        returns2: Second per-period simple return sample, aligned with
            ``returns1``.  Pairs with a missing value on either side are
            dropped.
        n_lags: Bartlett kernel lags; defaults to three.
        annualization: Periods per year used to annualize the difference and
            its standard error.

    Returns:
        The annualized difference test; statistics are NaN when either sample
        has no dispersion.

    Raises:
        ValueError: If the samples have different lengths, contain infinity,
            fewer than 24 complete pairs remain, or ``n_lags`` or
            ``annualization`` is invalid.
    """
    annual = _validate_annualization(annualization)
    lags = _validate_lags(n_lags)
    left = as_float64_1d(returns1, name="returns1", allow_empty=True, allow_all_nan=True)
    right = as_float64_1d(returns2, name="returns2", allow_empty=True, allow_all_nan=True)
    if left.size != right.size:
        msg = f"returns1 length {left.size} does not match returns2 length {right.size}"
        raise ValueError(msg)
    observed = ~np.isnan(left) & ~np.isnan(right)
    first = left[observed]
    second = right[observed]
    n_obs = int(first.size)
    if n_obs < _MIN_DIFFERENCE_OBSERVATIONS:
        msg = (
            "sharpe_difference_test requires at least "
            f"{_MIN_DIFFERENCE_OBSERVATIONS} paired observations, got {n_obs}"
        )
        raise ValueError(msg)
    mean_first = float(first.mean())
    mean_second = float(second.mean())
    scale_first = float(first.std(ddof=0))
    scale_second = float(second.std(ddof=0))
    tolerance_first = _DISPERSION_TOLERANCE * max(abs(mean_first), scale_first)
    tolerance_second = _DISPERSION_TOLERANCE * max(abs(mean_second), scale_second)
    if scale_first <= tolerance_first or scale_second <= tolerance_second:
        return _undefined_difference(n_obs, lags)
    ratio_first = mean_first / scale_first
    ratio_second = mean_second / scale_second
    influence = _influence_series(first, ratio_first, scale_first) - _influence_series(
        second, ratio_second, scale_second
    )
    variance = _bartlett_hac_variance(influence, lags)
    if not math.isfinite(variance) or variance <= 0.0:
        return _undefined_difference(n_obs, lags)
    root = math.sqrt(annual)
    difference = (ratio_first - ratio_second) * root
    se = math.sqrt(variance) * root
    t_stat = difference / se
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(t_stat)))
    return SharpeDifferenceTest(
        difference=difference,
        se=se,
        t_stat=t_stat,
        p_value=p_value,
        n_obs=n_obs,
        n_lags=lags,
    )


def _validate_finite(value: float, name: str) -> float:
    """Return a finite float or raise ``ValueError``."""
    result = float(value)
    if not math.isfinite(result):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return result


def expected_max_sharpe_ratio(
    n_trials: float,
    trial_sharpe_ratio_std: float,
    trial_sharpe_ratio_mean: float = 0.0,
) -> float:
    """Approximate the expected maximum Sharpe ratio of independent trials.

    Uses the Bailey and Lopez de Prado (2014) extreme-value approximation

    ``mean + std * ((1 - gamma) * Z^-1(1 - 1/N) + gamma * Z^-1(1 - 1/(N e)))``

    with the Euler-Mascheroni constant ``gamma``.

    Args:
        n_trials: Number of independent trials, at least one.
        trial_sharpe_ratio_std: Standard deviation of the trial Sharpe ratios,
            non-negative.
        trial_sharpe_ratio_mean: Mean of the trial Sharpe ratios.

    Returns:
        The expected maximum Sharpe ratio in the units of the trial Sharpe
        ratios.  A single trial or zero dispersion returns the mean.

    Raises:
        ValueError: If ``n_trials`` is less than one or any argument is not
            finite, or if the standard deviation is negative.
    """
    trials = _validate_finite(n_trials, "n_trials")
    spread = _validate_finite(trial_sharpe_ratio_std, "trial_sharpe_ratio_std")
    center = _validate_finite(trial_sharpe_ratio_mean, "trial_sharpe_ratio_mean")
    if trials < 1.0:
        msg = f"n_trials must be at least 1, got {n_trials!r}"
        raise ValueError(msg)
    if spread < 0.0:
        msg = f"trial_sharpe_ratio_std must be non-negative, got {trial_sharpe_ratio_std!r}"
        raise ValueError(msg)
    if trials == 1.0 or spread == 0.0:
        return center
    normal = NormalDist()
    first = normal.inv_cdf(1.0 - 1.0 / trials)
    second = normal.inv_cdf(1.0 - 1.0 / (trials * math.e))
    return center + spread * ((1.0 - _EULER_GAMMA) * first + _EULER_GAMMA * second)


def _probabilistic_sharpe_ratio_against(
    observed: FloatArray,
    benchmark: float,
    *,
    risk_free_rate: float,
    annualization: float,
) -> float:
    """Return the PSR of observed returns against a per-period benchmark."""
    count = int(observed.size)
    if count < _MIN_PSR_OBSERVATIONS:
        return _NAN
    ratio = _metrics.sharpe(
        observed,
        risk_free_rate,
        annualization=annualization,
        annualize=False,
        zero_risk="inf",
    )
    skewness = _metrics.skew(observed)
    raw_kurtosis = _metrics.kurtosis(observed) + 3.0
    if not (math.isfinite(ratio) and math.isfinite(skewness) and math.isfinite(raw_kurtosis)):
        return _NAN
    variance_adjustment = 1.0 - skewness * ratio + 0.25 * (raw_kurtosis - 1.0) * ratio**2
    if not math.isfinite(variance_adjustment) or variance_adjustment <= 0.0:
        return _NAN
    statistic = (ratio - benchmark) * math.sqrt(count - 1) / math.sqrt(variance_adjustment)
    return float(NormalDist().cdf(statistic))


def deflated_sharpe_ratio(
    returns: object,
    trial_sharpe_ratios: object,
    *,
    risk_free_rate: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the deflated Sharpe ratio of a selected strategy.

    The benchmark is the expected maximum Sharpe ratio of the search, computed
    from the count and sample standard deviation of the non-missing trial
    Sharpe ratios with a zero mean.  The result is the probabilistic Sharpe
    ratio of ``returns`` against that per-period benchmark, so trial Sharpe
    ratios must be expressed per period as well.

    Args:
        returns: One-dimensional per-period simple returns of the selected
            strategy; missing values are ignored.
        trial_sharpe_ratios: Per-period Sharpe ratios of every evaluated
            trial.  NaN entries are excluded; if any value is infinite the
            statistic is undefined.
        risk_free_rate: Annualized scalar risk-free rate.
        annualization: Periods per year.

    Returns:
        The probability that the selected strategy's true Sharpe ratio exceeds
        the selection benchmark, or NaN when the statistic is undefined.

    Raises:
        ValueError: If ``returns`` is not one-dimensional, ``trial_sharpe_ratios``
            is not one-dimensional, or ``returns`` contains infinity.
    """
    annual = _validate_annualization(annualization)
    values = as_float64_1d(returns, allow_empty=True, allow_all_nan=True)
    observed = values[~np.isnan(values)]
    trials = np.asarray(trial_sharpe_ratios, dtype=np.float64)
    if trials.ndim != 1:
        msg = f"trial_sharpe_ratios must be 1D, got shape {trials.shape}"
        raise ValueError(msg)
    if np.isinf(trials).any():
        return _NAN
    finite_trials = trials[~np.isnan(trials)]
    if finite_trials.size == 0:
        return _NAN
    spread = float(finite_trials.std(ddof=1)) if finite_trials.size > 1 else 0.0
    benchmark = expected_max_sharpe_ratio(float(finite_trials.size), spread)
    return _probabilistic_sharpe_ratio_against(
        observed,
        benchmark,
        risk_free_rate=risk_free_rate,
        annualization=annual,
    )


def probabilistic_sharpe_ratio(
    returns: object,
    *,
    risk_free_rate: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the probabilistic Sharpe ratio against a zero benchmark.

    This exposes the core metric with an explicit ``risk_free_rate`` name; it
    delegates to :func:`metriq.core.metrics.probabilistic_sharpe_ratio` so
    both entry points always agree.

    Args:
        returns: Per-period simple returns.
        risk_free_rate: Annualized scalar risk-free rate.
        annualization: Periods per year.

    Returns:
        The probability that the true per-period Sharpe ratio exceeds zero, or
        NaN when it is undefined.
    """
    return _metrics.probabilistic_sharpe_ratio(
        returns,
        risk_free_rate,
        annualization=annualization,
    )


def minimum_track_record_length(
    returns: object,
    *,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
    annualization: float = _DEFAULT_ANNUALIZATION,
    risk_free_rate: float = 0.0,
    include_skewness: bool = True,
    include_kurtosis: bool = True,
) -> MinimumTrackRecordLength:
    """Calculate the minimum track record length for a Sharpe ratio.

    The formula follows Bailey and Lopez de Prado: the observed per-period
    Sharpe ratio must exceed ``benchmark_sharpe``; skewness and raw kurtosis
    lengthen the required record.  Disabling either moment uses its normal
    value.

    Args:
        returns: Per-period simple returns.
        benchmark_sharpe: Per-period benchmark Sharpe ratio.
        confidence: Confidence level in ``(0, 1)``.
        annualization: Periods per year used to convert observations to years.
        risk_free_rate: Annualized scalar risk-free rate.
        include_skewness: Use the sample skewness instead of zero.
        include_kurtosis: Use the raw sample kurtosis instead of three.

    Returns:
        A :class:`MinimumTrackRecordLength` bundle; observations and years are
        NaN when the observed Sharpe does not exceed the benchmark.

    Raises:
        ValueError: If ``confidence`` or ``annualization`` is invalid.
    """
    annual = _validate_annualization(annualization)
    level = _validate_confidence(confidence)
    values = as_float64_1d(returns, allow_empty=True, allow_all_nan=True)
    observed = values[~np.isnan(values)]
    if observed.size < _MIN_SHARPE_OBSERVATIONS:
        return MinimumTrackRecordLength(_NAN, _NAN, level, benchmark_sharpe, _NAN)
    ratio = _metrics.sharpe(
        observed,
        risk_free_rate,
        annualization=annual,
        annualize=False,
        zero_risk="inf",
    )
    if not np.isfinite(ratio):
        return MinimumTrackRecordLength(_NAN, _NAN, level, benchmark_sharpe, ratio)
    if ratio <= benchmark_sharpe:
        return MinimumTrackRecordLength(_NAN, _NAN, level, benchmark_sharpe, ratio)
    skewness = _metrics.skew(observed) if include_skewness else 0.0
    raw_kurtosis = (_metrics.kurtosis(observed) + 3.0) if include_kurtosis else 3.0
    if not np.isfinite(skewness) or not np.isfinite(raw_kurtosis):
        return MinimumTrackRecordLength(_NAN, _NAN, level, benchmark_sharpe, ratio)
    z_value = NormalDist().inv_cdf(level)
    factor = 1.0 - skewness * ratio + ((raw_kurtosis - 1.0) / 4.0) * ratio**2
    observations = 1.0 + factor * (z_value / (ratio - benchmark_sharpe)) ** 2
    if not np.isfinite(observations) or observations < 0.0:
        return MinimumTrackRecordLength(_NAN, _NAN, level, benchmark_sharpe, ratio)
    return MinimumTrackRecordLength(
        observations,
        observations / annual,
        level,
        benchmark_sharpe,
        ratio,
    )
