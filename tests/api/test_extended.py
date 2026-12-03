"""Contracts for the extended official benchmark, risk, and inference API."""

from __future__ import annotations

import numpy as np
import pytest

import metriq as mq

pytestmark = pytest.mark.unit


def _returns(n_obs: int = 300, seed: int = 21) -> np.ndarray:
    """Return a deterministic return sample."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0006, 0.01, n_obs)


def _benchmark(n_obs: int = 300, seed: int = 22) -> np.ndarray:
    """Return a deterministic benchmark sample."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0004, 0.008, n_obs)


def _dates(n_obs: int) -> np.ndarray:
    """Return consecutive dates for a sample."""
    start = np.datetime64("2020-01-01", "D")
    return (start + np.arange(n_obs)).astype("datetime64[ns]")


def test_benchmark_functions_accept_raw_and_prepared() -> None:
    """Benchmark-relative functions accept Prepared input and raw arrays."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.prepare(benchmark, dates=dates, kind="returns")

    for name in ("capture", "up_capture", "down_capture", "up_down_capture"):
        function = getattr(mq, name)
        raw = function(prepared, benchmark_prepared)
        prepared_result = function(prepared, benchmark)
        assert raw == pytest.approx(prepared_result)

    alpha, beta = mq.alpha_beta(prepared, benchmark_prepared)
    assert np.isfinite(alpha)
    assert np.isfinite(beta)
    assert mq.information_ratio(prepared, benchmark_prepared) == pytest.approx(
        float(np.mean(returns - benchmark) / np.std(returns - benchmark, ddof=1))
    )
    batting = mq.batting_average(prepared, benchmark_prepared)
    assert 0.0 <= batting.overall <= 1.0
    assert 0.0 <= batting.up_market <= 1.0
    assert 0.0 <= batting.down_market <= 1.0


def test_benchmark_metrics_namespace_matches_functions() -> None:
    """BenchmarkMetrics aligns once and delegates to the canonical functions."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.prepare(benchmark, dates=dates, kind="returns")
    metrics = prepared.compare(benchmark_prepared)

    assert metrics.alpha_beta == pytest.approx(mq.alpha_beta(prepared, benchmark_prepared))
    assert metrics.alpha == pytest.approx(mq.alpha(prepared, benchmark_prepared))
    assert metrics.beta == pytest.approx(mq.beta(prepared, benchmark_prepared))
    assert metrics.correlation == pytest.approx(mq.correlation(prepared, benchmark_prepared))
    assert metrics.r_squared == pytest.approx(mq.r_squared(prepared, benchmark_prepared))
    assert metrics.information_ratio == pytest.approx(
        mq.information_ratio(prepared, benchmark_prepared)
    )
    assert metrics.annualized_information_ratio == pytest.approx(
        mq.annualized_information_ratio(prepared, benchmark_prepared)
    )
    assert metrics.treynor_ratio == pytest.approx(mq.treynor_ratio(prepared, benchmark_prepared))
    assert metrics.up_alpha_beta == pytest.approx(mq.up_alpha_beta(prepared, benchmark_prepared))
    assert metrics.down_alpha_beta == pytest.approx(
        mq.down_alpha_beta(prepared, benchmark_prepared)
    )
    assert metrics.beta_fragility_heuristic == pytest.approx(
        mq.beta_fragility_heuristic(prepared, benchmark_prepared)
    )
    assert metrics.capture == pytest.approx(mq.capture(prepared, benchmark_prepared))
    assert metrics.up_capture == pytest.approx(mq.up_capture(prepared, benchmark_prepared))
    assert metrics.down_capture == pytest.approx(mq.down_capture(prepared, benchmark_prepared))
    assert metrics.up_down_capture == pytest.approx(
        mq.up_down_capture(prepared, benchmark_prepared)
    )
    assert metrics.batting_average == mq.batting_average(prepared, benchmark_prepared)
    assert metrics.tracking_error == pytest.approx(mq.tracking_error(prepared, benchmark_prepared))
    assert metrics.active_premium == pytest.approx(mq.active_premium(prepared, benchmark_prepared))
    assert metrics.m_squared == pytest.approx(mq.m_squared(prepared, benchmark_prepared))


def test_benchmark_metrics_accepts_raw_benchmark() -> None:
    """A raw benchmark falls back to the strategy dates."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    metrics = prepared.compare(benchmark)
    assert np.isfinite(metrics.correlation)


def test_benchmark_metrics_accepts_explicit_benchmark_dates() -> None:
    """Explicit benchmark dates are passed to prepare."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    metrics = prepared.compare(benchmark, benchmark_dates=dates, benchmark_kind="returns")
    assert np.isfinite(metrics.correlation)


def test_benchmark_metrics_reraises_unrelated_prepare_errors() -> None:
    """An empty benchmark is rejected instead of silently aligned."""
    prepared = mq.prepare(_returns(), dates=_dates(300), kind="returns")
    with pytest.raises(ValueError, match="empty"):
        prepared.compare(np.array([]))


def test_benchmark_metrics_reject_series_rf() -> None:
    """Benchmark alpha requires a scalar risk-free rate."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    rf = np.full(returns.size, 0.01)
    prepared = mq.prepare(returns, dates=dates, kind="returns", rf=rf)
    benchmark_prepared = mq.prepare(benchmark, dates=dates, kind="returns")
    with pytest.raises(TypeError, match="scalar risk-free"):
        _ = prepared.compare(benchmark_prepared).alpha


def test_benchmark_alignment_uses_common_dates() -> None:
    """A benchmark starting later still aligns and yields a finite capture."""
    returns = _returns()
    dates = _dates(returns.size)
    benchmark = _benchmark()
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    shifted = mq.prepare(benchmark[50:], dates=dates[50:], kind="returns")
    aligned = mq.capture(prepared, shifted)
    assert np.isfinite(aligned)


def test_risk_measures_bounds_and_weighting() -> None:
    """Drawdown risk measures respect their ordering and weights."""
    returns = _returns()
    prepared = mq.prepare(returns, dates=_dates(returns.size), kind="returns")
    beta = 0.95
    assert mq.dar(prepared, beta=beta) <= mq.cdar(prepared, beta=beta)
    assert mq.cdar(prepared, beta=beta) <= mq.edar(prepared, beta=beta)

    weights = np.linspace(0.5, 1.5, returns.size)
    weighted = mq.evar(prepared, sample_weight=weights)
    unweighted = mq.evar(prepared)
    assert np.isfinite(weighted)
    assert weighted != pytest.approx(unweighted)

    assert mq.gini(prepared) >= 0.0
    assert mq.mad(prepared) >= 0.0
    assert mq.entropic_risk(prepared) >= 0.0
    assert mq.first_lower_partial_moment(prepared) >= 0.0
    assert mq.fourth_lower_partial_moment(prepared) >= 0.0


def test_prepared_methods_and_metrics_namespace_agree() -> None:
    """Extended scalar methods match canonical functions and namespace values."""
    returns = _returns()
    prepared = mq.prepare(returns, dates=_dates(returns.size), kind="returns")
    names = (
        "downside_risk",
        "stability",
        "evar",
        "edar",
        "dar",
        "cdar",
        "gini",
        "mad",
        "entropic_risk",
        "first_lower_partial_moment",
        "fourth_lower_partial_moment",
        "probabilistic_sharpe_ratio",
    )
    metrics = prepared.metrics()
    for name in names:
        assert name in mq.METRIC_NAMES
        assert getattr(prepared, name)() == getattr(mq, name)(prepared)
        assert metrics[name] == getattr(mq, name)(prepared)


def test_inference_results_are_structured() -> None:
    """Inference functions return the documented result bundles."""
    returns = _returns()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")

    interval = mq.sharpe_confidence_interval(prepared)
    assert prepared.sharpe_confidence_interval().n_obs == returns.size
    assert interval.n_obs == returns.size
    assert interval.ci_lower <= interval.sr_an <= interval.ci_upper
    assert 0.0 <= interval.p_value <= 1.0

    trials = np.linspace(-0.05, 0.2, 25)
    deflated = mq.deflated_sharpe_ratio(prepared, trials)
    assert 0.0 <= deflated <= 1.0
    expected = mq.expected_max_sharpe_ratio(25, float(np.std(trials, ddof=1)))
    assert np.isfinite(expected)

    other = _benchmark()
    difference = mq.sharpe_difference_test(prepared, other, other_dates=dates, other_kind="returns")
    assert difference.n_obs == returns.size
    assert np.isfinite(difference.difference)
    assert 0.0 <= difference.p_value <= 1.0


def test_benchmark_functions_require_matching_lengths() -> None:
    """A raw benchmark whose values and dates disagree is rejected."""
    prepared = mq.prepare(_returns(), dates=_dates(300), kind="returns")
    with pytest.raises(ValueError, match="length"):
        mq.information_ratio(prepared, _benchmark(200), benchmark_dates=_dates(300))


def test_rolling_api_alignment_and_warmup() -> None:
    """Rolling functions return full-length arrays with a window warm-up."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    for name in (
        "rolling_sharpe",
        "rolling_sortino",
        "rolling_volatility",
        "rolling_downside_risk",
        "rolling_max_drawdown",
        "rolling_cagr",
    ):
        result = getattr(mq, name)(prepared, 60)
        assert result.shape == returns.shape
        assert np.isnan(result[:59]).all()
        assert np.isfinite(result[59:]).all()
    for name in (
        "rolling_beta",
        "rolling_alpha",
        "rolling_capture",
        "rolling_excess_sharpe",
        "rolling_up_capture",
        "rolling_down_capture",
        "rolling_up_down_capture",
        "rolling_correlation",
    ):
        result = getattr(mq, name)(prepared, benchmark, 60)
        assert result.shape == returns.shape
        assert np.isnan(result[:59]).all()
    alpha, beta = mq.rolling_alpha_beta(prepared, benchmark, 60)
    assert alpha.shape == returns.shape
    assert beta.shape == returns.shape
    assert np.isnan(alpha[:59]).all()
    assert np.isnan(beta[:59]).all()
    prices = np.cumprod(1.0 + returns) * 100.0
    price_prepared = mq.prepare(prices, dates=dates, kind="prices")
    price_drawdown = mq.rolling_max_drawdown(price_prepared, 60)
    assert price_drawdown.shape == returns.shape
    assert np.isnan(price_drawdown[:59]).all()


def test_benchmark_preparation_reraises_unrelated_errors() -> None:
    """An empty benchmark is rejected rather than silently aligned."""
    prepared = mq.prepare(_returns(), dates=_dates(300), kind="returns")
    with pytest.raises(ValueError, match="empty"):
        mq.capture(prepared, np.array([]))


def test_p0_benchmark_api_variants() -> None:
    """Tracking error, active premium, and M-squared variants reach the core."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.prepare(benchmark, dates=dates, kind="returns")

    assert mq.tracking_error(prepared, benchmark_prepared, annualize=False) == pytest.approx(
        mq.tracking_error(prepared, benchmark_prepared) / np.sqrt(prepared.annualization)
    )
    assert mq.active_premium(prepared, benchmark_prepared, basis="arithmetic") != pytest.approx(
        mq.active_premium(prepared, benchmark_prepared)
    )

    standard = mq.m_squared(prepared, benchmark_prepared)
    assert mq.m_squared(prepared, benchmark_prepared, return_basis="mean") != pytest.approx(
        standard
    )
    assert mq.m_squared(prepared, benchmark_prepared, sortino=True) != pytest.approx(standard)
    assert mq.m_squared(prepared, benchmark_prepared, excess=True) != pytest.approx(standard)
    assert mq.m_squared(
        prepared, benchmark_prepared, excess=True, basis="arithmetic"
    ) != pytest.approx(mq.m_squared(prepared, benchmark_prepared, excess=True))


def test_minimum_track_record_length_api() -> None:
    """MinTRL returns a dataclass through both public names."""
    returns = _returns()
    prepared = mq.prepare(returns, dates=_dates(returns.size), kind="returns")
    result = mq.minimum_track_record_length(prepared, benchmark_sharpe=-0.1)
    assert result == prepared.minimum_track_record_length(benchmark_sharpe=-0.1)
    assert result == prepared.min_trl(benchmark_sharpe=-0.1)
    assert mq.min_trl(prepared, benchmark_sharpe=-0.1) == result
    assert "minimum_track_record_length" not in mq.METRIC_NAMES
    assert "min_trl" not in mq.METRIC_NAMES
    assert np.isfinite(result.observations)
    assert result.years == pytest.approx(result.observations / prepared.annualization)
    ignored = prepared.minimum_track_record_length(
        benchmark_sharpe=-0.1,
        include_skewness=False,
        include_kurtosis=False,
    )
    assert ignored != result


def test_drawdown_duration_api() -> None:
    """The current drawdown dataclass exposes peak, trough, depth, and recovery."""
    returns = np.array([0.01, 0.02, -0.05, -0.02, 0.01])
    dates = _dates(returns.size)
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    duration = prepared.drawdown().duration
    assert isinstance(duration, mq.DrawdownDuration)
    assert duration.recovered is False
    assert duration.depth < 0.0
    assert duration.duration_days == 3.0
    assert 0.0 <= duration.recovery_fraction <= 1.0
    assert duration.peak < duration.trough <= dates[-1]

    rising = np.array([0.01, 0.01, 0.01])
    rising_prepared = mq.prepare(rising, dates=_dates(rising.size), kind="returns")
    assert rising_prepared.drawdown().duration is None
