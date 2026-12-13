"""Inference primitive tests with exact expected values."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from statistics import NormalDist
from typing import Any, cast

import numpy as np
import pytest

import metriq.core.inference as inference_module
from metriq.core.inference import (
    MinimumTrackRecordLength,
    SharpeConfidenceInterval,
    SharpeDifferenceTest,
    deflated_sharpe_ratio,
    expected_max_sharpe_ratio,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_confidence_interval,
    sharpe_difference_test,
)
from metriq.core.metrics import kurtosis as _metric_kurtosis
from metriq.core.metrics import probabilistic_sharpe_ratio as metrics_psr
from metriq.core.metrics import sharpe as _metric_sharpe
from metriq.core.metrics import skew as _metric_skew

pytestmark = pytest.mark.unit

RETURNS = np.array([0.01, -0.02, 0.03, 0.005, -0.01, 0.02, 0.015, -0.005])
ANNUALIZATION = 12.0
EULER_GAMMA = 0.5772156649015329


def _excess(returns: np.ndarray, risk_free: float, annualization: float) -> np.ndarray:
    """Return per-period excess returns for a scalar annualized rate."""
    rate = (1.0 + risk_free) ** (1.0 / annualization) - 1.0
    return returns - rate


def _influence(excess: np.ndarray, ratio: float, scale: float) -> np.ndarray:
    """Return the Sharpe ratio influence series used by the HAC estimator."""
    standardized = (excess - excess.mean()) / scale
    return standardized - 0.5 * ratio * (standardized**2 - 1.0)


def _hac_variance(series: np.ndarray, n_lags: int) -> float:
    """Return the Bartlett HAC variance of the mean of a series."""
    count = series.size
    effective = min(n_lags, count - 1)
    long_run = float(np.dot(series, series)) / count
    for lag in range(1, effective + 1):
        weight = 1.0 - lag / (effective + 1.0)
        long_run += 2.0 * weight * float(np.dot(series[lag:], series[:-lag])) / count
    return long_run / count


def test_iid_confidence_interval_hand_calculation() -> None:
    """The IID interval uses (1 + sr**2 / 2) / T and annualizes by sqrt(A)."""
    risk_free = 0.02
    excess = _excess(RETURNS, risk_free, ANNUALIZATION)
    ratio = excess.mean() / excess.std(ddof=0)
    variance = (1.0 + 0.5 * ratio**2) / RETURNS.size
    sr_an = ratio * math.sqrt(ANNUALIZATION)
    se_an = math.sqrt(variance) * math.sqrt(ANNUALIZATION)
    critical = NormalDist().inv_cdf(0.975)
    result = sharpe_confidence_interval(
        RETURNS,
        confidence=0.95,
        annualization=ANNUALIZATION,
        risk_free=risk_free,
    )
    assert isinstance(result, SharpeConfidenceInterval)
    assert result.method == "iid_normal"
    assert result.n_obs == RETURNS.size
    assert result.n_lags == 0
    assert result.sr_an == pytest.approx(sr_an)
    assert result.se_an == pytest.approx(se_an)
    assert result.ci_lower == pytest.approx(sr_an - critical * se_an)
    assert result.ci_upper == pytest.approx(sr_an + critical * se_an)
    assert result.t_stat == pytest.approx(sr_an / se_an)
    assert result.p_value == pytest.approx(2.0 * (1.0 - NormalDist().cdf(abs(sr_an / se_an))))


def test_iid_confidence_interval_respects_null_sharpe() -> None:
    """The t statistic centers the annualized estimate on the null Sharpe ratio."""
    result = sharpe_confidence_interval(RETURNS, null_sharpe=0.5)
    shifted = result.sr_an - 0.5
    assert result.t_stat == pytest.approx(shifted / result.se_an)


def test_hac_confidence_interval_hand_calculation() -> None:
    """The HAC interval uses the influence function and Bartlett kernel."""
    risk_free = 0.01
    n_lags = 2
    excess = _excess(RETURNS, risk_free, ANNUALIZATION)
    ratio = excess.mean() / excess.std(ddof=0)
    variance = _hac_variance(_influence(excess, ratio, excess.std(ddof=0)), n_lags)
    sr_an = ratio * math.sqrt(ANNUALIZATION)
    se_an = math.sqrt(variance) * math.sqrt(ANNUALIZATION)
    result = sharpe_confidence_interval(
        RETURNS,
        method="hac",
        n_lags=n_lags,
        annualization=ANNUALIZATION,
        risk_free=risk_free,
    )
    assert result.method == "hac"
    assert result.n_lags == n_lags
    assert result.sr_an == pytest.approx(sr_an)
    assert result.se_an == pytest.approx(se_an)
    assert result.t_stat == pytest.approx(sr_an / se_an)
    assert result.p_value == pytest.approx(2.0 * (1.0 - NormalDist().cdf(abs(sr_an / se_an))))


def test_hac_confidence_interval_uses_qis_lag_rule() -> None:
    """An omitted lag count follows floor(4 * (T / 100) ** (2 / 9))."""
    expected_lags = math.floor(4.0 * (RETURNS.size / 100.0) ** (2.0 / 9.0))
    automatic = sharpe_confidence_interval(RETURNS, method="hac")
    explicit = sharpe_confidence_interval(RETURNS, method="hac", n_lags=expected_lags)
    assert expected_lags == 2
    assert automatic.n_lags == expected_lags
    assert automatic.se_an == pytest.approx(explicit.se_an)


def test_confidence_interval_nan_handling_and_validation() -> None:
    """Undefined statistics are NaN and invalid options raise."""
    single = sharpe_confidence_interval([0.01])
    assert single.n_obs == 1
    assert np.isnan(single.sr_an)
    assert np.isnan(single.se_an)
    assert np.isnan(single.p_value)

    empty = sharpe_confidence_interval([], method="hac")
    assert empty.n_obs == 0
    assert np.isnan(empty.ci_lower)

    constant = sharpe_confidence_interval([0.01, 0.01, 0.01])
    assert np.isnan(constant.sr_an)

    with_nan = sharpe_confidence_interval([0.01, np.nan, 0.02, -0.01])
    without_nan = sharpe_confidence_interval([0.01, 0.02, -0.01])
    assert with_nan.n_obs == 3
    assert with_nan.sr_an == pytest.approx(without_nan.sr_an)

    with pytest.raises(ValueError, match="method"):
        sharpe_confidence_interval(RETURNS, method="bootstrap")
    with pytest.raises(ValueError, match="confidence"):
        sharpe_confidence_interval(RETURNS, confidence=1.0)
    with pytest.raises(ValueError, match="annualization"):
        sharpe_confidence_interval(RETURNS, annualization=0.0)
    with pytest.raises(ValueError, match="n_lags"):
        sharpe_confidence_interval(RETURNS, method="hac", n_lags=-1)


def _paired_samples() -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic paired samples with at least 24 observations."""
    index = np.arange(30.0)
    first = 0.004 + 0.010 * np.sin(0.7 * index) + 0.002 * np.cos(0.3 * index)
    second = 0.002 + 0.008 * np.sin(0.5 * index + 0.4) + 0.003 * np.cos(0.9 * index)
    return first, second


def test_sharpe_difference_hand_calculation() -> None:
    """The paired test uses ddof=0 moments, Ledoit-Wolf influence series, and HAC."""
    first, second = _paired_samples()
    n_lags = 3
    mean_first = first.mean()
    mean_second = second.mean()
    scale_first = first.std(ddof=0)
    scale_second = second.std(ddof=0)
    ratio_first = mean_first / scale_first
    ratio_second = mean_second / scale_second
    influence = _influence(first, ratio_first, scale_first) - _influence(
        second, ratio_second, scale_second
    )
    variance = _hac_variance(influence, n_lags)
    root = math.sqrt(ANNUALIZATION)
    difference = (ratio_first - ratio_second) * root
    se = math.sqrt(variance) * root
    t_stat = difference / se
    expected_p = 2.0 * (1.0 - NormalDist().cdf(abs(t_stat)))
    result = sharpe_difference_test(first, second, annualization=ANNUALIZATION)
    assert isinstance(result, SharpeDifferenceTest)
    assert result.n_obs == first.size
    assert result.n_lags == n_lags
    assert result.difference == pytest.approx(difference)
    assert result.se == pytest.approx(se)
    assert result.t_stat == pytest.approx(t_stat)
    assert result.p_value == pytest.approx(expected_p)


def test_sharpe_difference_drops_nan_pairs() -> None:
    """A NaN on either side removes the whole pair."""
    first, second = _paired_samples()
    first_with_nan = np.concatenate(([np.nan], first))
    second_with_nan = np.concatenate(([0.5], second))
    dropped = sharpe_difference_test(first_with_nan, second_with_nan)
    reference = sharpe_difference_test(first, second)
    assert dropped.n_obs == first.size
    assert dropped.difference == pytest.approx(reference.difference)
    assert dropped.se == pytest.approx(reference.se)


def test_sharpe_difference_validation() -> None:
    """Too few pairs, length mismatch, infinity, and zero dispersion are handled."""
    first, second = _paired_samples()
    with pytest.raises(ValueError, match="at least 24"):
        sharpe_difference_test(first[:23], second[:23])
    with pytest.raises(ValueError, match="does not match"):
        sharpe_difference_test(first, second[:-1])
    bad = first.copy()
    bad[0] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        sharpe_difference_test(bad, second)
    with pytest.raises(ValueError, match="n_lags"):
        sharpe_difference_test(first, second, n_lags=-1)
    constant = np.full(first.size, 0.01)
    undefined = sharpe_difference_test(constant, second)
    assert np.isnan(undefined.difference)
    assert np.isnan(undefined.se)
    assert np.isnan(undefined.p_value)


def test_expected_max_sharpe_ratio_formula() -> None:
    """The extreme-value formula matches a direct NormalDist calculation."""
    n_trials = 25.0
    spread = 0.7
    center = 0.2
    normal = NormalDist()
    expected = center + spread * (
        (1.0 - EULER_GAMMA) * normal.inv_cdf(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * normal.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )
    assert expected_max_sharpe_ratio(n_trials, spread, center) == pytest.approx(expected)
    assert expected_max_sharpe_ratio(1.0, spread, center) == pytest.approx(center)
    assert expected_max_sharpe_ratio(n_trials, 0.0, center) == pytest.approx(center)


def test_expected_max_sharpe_ratio_validation() -> None:
    """Non-finite inputs and invalid trial counts raise."""
    with pytest.raises(ValueError, match="n_trials"):
        expected_max_sharpe_ratio(0.5, 0.1)
    with pytest.raises(ValueError, match="n_trials"):
        expected_max_sharpe_ratio(math.inf, 0.1)
    with pytest.raises(ValueError, match="trial_sharpe_ratio_std"):
        expected_max_sharpe_ratio(10.0, -0.1)
    with pytest.raises(ValueError, match="trial_sharpe_ratio_std"):
        expected_max_sharpe_ratio(10.0, math.nan)
    with pytest.raises(ValueError, match="trial_sharpe_ratio_mean"):
        expected_max_sharpe_ratio(10.0, 0.1, math.inf)


def test_deflated_sharpe_ratio_hand_calculation() -> None:
    """The DSR benchmarks the PSR at the expected maximum trial Sharpe ratio."""
    index = np.arange(40.0)
    returns = 0.003 + 0.010 * np.sin(0.6 * index) + 0.004 * np.cos(0.25 * index)
    trials = np.array([0.05, -0.02, 0.10, np.nan, 0.03, -0.04, 0.08])
    finite_trials = trials[~np.isnan(trials)]
    spread = finite_trials.std(ddof=1)
    benchmark = expected_max_sharpe_ratio(float(finite_trials.size), spread)
    risk_free_rate = 0.01
    ratio = _metric_sharpe(
        returns,
        risk_free_rate,
        annualization=ANNUALIZATION,
        annualize=False,
        zero_risk="inf",
    )
    skewness = _metric_skew(returns)
    raw_kurtosis = _metric_kurtosis(returns) + 3.0
    variance_adjustment = 1.0 - skewness * ratio + 0.25 * (raw_kurtosis - 1.0) * ratio**2
    statistic = (ratio - benchmark) * math.sqrt(returns.size - 1) / math.sqrt(variance_adjustment)
    expected = NormalDist().cdf(statistic)
    result = deflated_sharpe_ratio(
        returns,
        trials,
        risk_free_rate=risk_free_rate,
        annualization=ANNUALIZATION,
    )
    assert result == pytest.approx(expected)


def test_deflated_sharpe_ratio_nan_handling_and_validation() -> None:
    """Missing trials are dropped; degenerate inputs are NaN or raise."""
    index = np.arange(40.0)
    returns = 0.003 + 0.010 * np.sin(0.6 * index)
    with_nan = returns.copy()
    with_nan[0] = np.nan
    assert deflated_sharpe_ratio(with_nan, [0.1, 0.2, 0.3]) == pytest.approx(
        deflated_sharpe_ratio(returns[1:], [0.1, 0.2, 0.3])
    )
    assert np.isnan(deflated_sharpe_ratio(returns, [np.nan, np.nan]))
    assert np.isnan(deflated_sharpe_ratio(returns, [0.1, np.inf]))
    assert np.isnan(deflated_sharpe_ratio([0.01, 0.02], [0.1, 0.2]))
    with pytest.raises(ValueError, match="1D"):
        deflated_sharpe_ratio(np.column_stack((returns, returns)), [0.1, 0.2])
    with pytest.raises(ValueError, match="1D"):
        deflated_sharpe_ratio(returns, [[0.1], [0.2]])


def test_probabilistic_sharpe_ratio_matches_metric() -> None:
    """The explicit-risk-free wrapper delegates to the core metric."""
    expected = metrics_psr(RETURNS, 0.02, annualization=ANNUALIZATION)
    assert probabilistic_sharpe_ratio(
        RETURNS, risk_free_rate=0.02, annualization=ANNUALIZATION
    ) == pytest.approx(expected)
    assert np.isnan(probabilistic_sharpe_ratio([0.01]))


def test_sharpe_confidence_interval_rejects_bool_lags() -> None:
    """A boolean lag count is rejected instead of passing as one lag."""
    truthy = True
    with pytest.raises(ValueError, match="n_lags must be a non-negative integer"):
        sharpe_confidence_interval(RETURNS, method="hac", n_lags=cast("int", truthy))


def test_sharpe_confidence_interval_rejects_text_lags() -> None:
    """Text lag counts are ValueErrors from the shared validator."""
    with pytest.raises(ValueError, match="n_lags must be a non-negative integer"):
        sharpe_confidence_interval(RETURNS, method="hac", n_lags=cast("int", "3"))


def test_sharpe_confidence_interval_constant_returns_undefined() -> None:
    """Zero-variance samples yield an undefined (NaN) HAC interval."""
    result = sharpe_confidence_interval(np.full(50, 0.01), method="hac")
    assert np.isnan(result.sr_an)


def test_result_bundles_are_frozen() -> None:
    """The result bundles are immutable value objects."""
    result = sharpe_confidence_interval(RETURNS)
    with pytest.raises(FrozenInstanceError):
        cast("Any", result).sr_an = 0.0


def test_minimum_track_record_length_hand_computed() -> None:
    """Minimum track record length follows the Bailey-Lopez de Prado formula."""
    ratio = _metric_sharpe(RETURNS, annualization=ANNUALIZATION, annualize=False, zero_risk="inf")
    skewness = _metric_skew(RETURNS)
    raw_kurtosis = _metric_kurtosis(RETURNS) + 3.0
    z_value = NormalDist().inv_cdf(0.95)
    factor = 1.0 - skewness * ratio + ((raw_kurtosis - 1.0) / 4.0) * ratio**2
    expected = 1.0 + factor * (z_value / ratio) ** 2
    result = minimum_track_record_length(RETURNS, annualization=ANNUALIZATION)
    assert isinstance(result, MinimumTrackRecordLength)
    assert result.observations == pytest.approx(expected)
    assert result.years == pytest.approx(expected / ANNUALIZATION)
    assert result.observed_sharpe == pytest.approx(ratio)
    ignored = minimum_track_record_length(
        RETURNS,
        annualization=ANNUALIZATION,
        include_skewness=False,
        include_kurtosis=False,
    )
    expected_ignored = 1.0 + (1.0 + 0.5 * ratio**2) * (z_value / ratio) ** 2
    assert ignored.observations == pytest.approx(expected_ignored)


def test_minimum_track_record_length_undefined_cases() -> None:
    """A short sample or a non-exceeded benchmark yields NaN."""
    short = minimum_track_record_length([0.01])
    assert math.isnan(short.observations)
    assert math.isnan(short.years)
    below = minimum_track_record_length(RETURNS, benchmark_sharpe=10.0)
    assert math.isnan(below.observations)
    with pytest.raises(ValueError, match="confidence"):
        minimum_track_record_length(RETURNS, confidence=1.0)
    with pytest.raises(ValueError, match="annualization"):
        minimum_track_record_length(RETURNS, annualization=0.0)


def test_minimum_track_record_length_moment_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-finite Sharpe, non-finite moments, and negative length yield NaN."""
    constant = minimum_track_record_length([0.01, 0.01, 0.01])
    assert math.isnan(constant.observations)
    two = minimum_track_record_length([0.01, 0.02])
    assert math.isnan(two.observations)
    monkeypatch.setattr(inference_module._metrics, "skew", lambda _values: 100.0)
    monkeypatch.setattr(inference_module._metrics, "kurtosis", lambda _values: -3.0)
    negative = minimum_track_record_length(RETURNS)
    assert math.isnan(negative.observations)
