"""Contracts for the extended official benchmark, risk, and inference API."""

from __future__ import annotations

import numpy as np
import pytest

import metriq as mq
from metriq.api import functions as api_functions
from metriq.core import benchmark as core_benchmark
from metriq.core import metrics as core_metrics
from metriq.core import periods as core_periods
from metriq.core import rolling as core_rolling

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
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")

    comparison = prepared.compare(benchmark_prepared)
    reduced = prepared.compare(benchmark)
    for name in ("capture", "up_capture", "down_capture", "up_down_capture"):
        assert getattr(comparison, name)() == pytest.approx(getattr(reduced, name)())

    alpha, beta = prepared.compare(benchmark_prepared).alpha_beta()
    assert np.isfinite(alpha)
    assert np.isfinite(beta)
    assert prepared.compare(benchmark_prepared).information_ratio() == pytest.approx(
        float(np.mean(returns - benchmark) / np.std(returns - benchmark, ddof=1))
    )
    batting = prepared.compare(benchmark_prepared).batting_average()
    assert 0.0 <= batting.overall <= 1.0
    assert 0.0 <= batting.up_market <= 1.0
    assert 0.0 <= batting.down_market <= 1.0


def test_benchmark_metrics_namespace_matches_functions() -> None:
    """BenchmarkMetrics aligns once and delegates to the canonical functions."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")
    metrics = prepared.compare(benchmark_prepared)

    assert metrics.alpha_beta() == pytest.approx(prepared.compare(benchmark_prepared).alpha_beta())
    assert metrics.alpha() == pytest.approx(prepared.compare(benchmark_prepared).alpha())
    assert metrics.beta() == pytest.approx(prepared.compare(benchmark_prepared).beta())
    assert metrics.correlation() == pytest.approx(
        prepared.compare(benchmark_prepared).correlation()
    )
    assert metrics.r_squared() == pytest.approx(prepared.compare(benchmark_prepared).r_squared())
    assert metrics.information_ratio() == pytest.approx(
        prepared.compare(benchmark_prepared).information_ratio()
    )
    assert metrics.annualized_information_ratio() == pytest.approx(
        prepared.compare(benchmark_prepared).annualized_information_ratio()
    )
    assert metrics.treynor_ratio() == pytest.approx(
        prepared.compare(benchmark_prepared).treynor_ratio()
    )
    assert metrics.up_alpha_beta() == pytest.approx(
        prepared.compare(benchmark_prepared).up_alpha_beta()
    )
    assert metrics.down_alpha_beta() == pytest.approx(
        prepared.compare(benchmark_prepared).down_alpha_beta()
    )
    assert metrics.beta_fragility_heuristic() == pytest.approx(
        prepared.compare(benchmark_prepared).beta_fragility_heuristic()
    )
    assert metrics.capture() == pytest.approx(prepared.compare(benchmark_prepared).capture())
    assert metrics.up_capture() == pytest.approx(prepared.compare(benchmark_prepared).up_capture())
    assert metrics.down_capture() == pytest.approx(
        prepared.compare(benchmark_prepared).down_capture()
    )
    assert metrics.up_down_capture() == pytest.approx(
        prepared.compare(benchmark_prepared).up_down_capture()
    )
    assert metrics.batting_average() == prepared.compare(benchmark_prepared).batting_average()
    assert metrics.tracking_error() == pytest.approx(
        prepared.compare(benchmark_prepared).tracking_error()
    )
    assert metrics.active_premium() == pytest.approx(
        prepared.compare(benchmark_prepared).active_premium()
    )
    assert metrics.m_squared() == pytest.approx(prepared.compare(benchmark_prepared).m_squared())


def test_benchmark_metrics_accepts_raw_benchmark() -> None:
    """A raw benchmark falls back to the strategy dates."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    metrics = prepared.compare(benchmark)
    assert np.isfinite(metrics.correlation())


def test_benchmark_metrics_accepts_explicit_benchmark_dates() -> None:
    """Explicit benchmark dates are passed to prepare."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    metrics = prepared.compare(benchmark, benchmark_dates=dates, benchmark_kind="returns")
    assert np.isfinite(metrics.correlation())


def test_benchmark_metrics_reraises_unrelated_prepare_errors() -> None:
    """An empty benchmark is rejected instead of silently aligned."""
    prepared = mq.metrics(_returns(), dates=_dates(300), kind="returns")
    with pytest.raises(ValueError, match="empty"):
        prepared.compare(np.array([]))


def test_benchmark_metrics_reject_series_rf() -> None:
    """Benchmark alpha requires a scalar risk-free rate."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    rf = np.full(returns.size, 0.01)
    prepared = mq.metrics(returns, dates=dates, kind="returns", rf=rf)
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")
    with pytest.raises(TypeError, match="scalar risk-free"):
        _ = prepared.compare(benchmark_prepared).alpha()


def test_benchmark_alignment_uses_common_dates() -> None:
    """A benchmark starting later still aligns and yields a finite capture."""
    returns = _returns()
    dates = _dates(returns.size)
    benchmark = _benchmark()
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    shifted = mq.metrics(benchmark[50:], dates=dates[50:], kind="returns")
    aligned = prepared.compare(shifted).capture()
    assert np.isfinite(aligned)


def test_risk_measures_bounds_and_weighting() -> None:
    """Drawdown risk measures respect their ordering and weights."""
    returns = _returns()
    prepared = mq.metrics(returns, dates=_dates(returns.size), kind="returns")
    beta = 0.95
    assert prepared.dar(beta=beta) <= prepared.cdar(beta=beta)
    assert prepared.cdar(beta=beta) <= prepared.edar(beta=beta)

    weights = np.linspace(0.5, 1.5, returns.size)
    weighted = prepared.evar(sample_weight=weights)
    unweighted = prepared.evar()
    assert np.isfinite(weighted)
    assert weighted != pytest.approx(unweighted)

    assert prepared.gini() >= 0.0
    assert prepared.mad() >= 0.0
    assert prepared.entropic_risk() >= 0.0
    assert prepared.first_lower_partial_moment() >= 0.0
    assert prepared.fourth_lower_partial_moment() >= 0.0


def test_methods_and_results_agree() -> None:
    """Extended scalar methods match canonical functions and namespace values."""
    returns = _returns()
    prepared = mq.metrics(returns, dates=_dates(returns.size), kind="returns")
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
    metrics = prepared.compute()
    for name in names:
        assert getattr(prepared, name)() == getattr(metrics, name)


def test_inference_results_are_structured() -> None:
    """Inference functions return the documented result bundles."""
    returns = _returns()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")

    interval = prepared.sharpe_confidence_interval()
    assert prepared.sharpe_confidence_interval().n_obs == returns.size
    assert interval.n_obs == returns.size
    assert interval.ci_lower <= interval.sr_an <= interval.ci_upper
    assert 0.0 <= interval.p_value <= 1.0

    trials = np.linspace(-0.05, 0.2, 25)
    deflated = prepared.deflated_sharpe_ratio(trials)
    assert 0.0 <= deflated <= 1.0
    expected = mq.Metrics.expected_max_sharpe_ratio(25, float(np.std(trials, ddof=1)))
    assert np.isfinite(expected)

    other = _benchmark()
    difference = prepared.sharpe_difference_test(other, other_dates=dates, other_kind="returns")
    assert difference.n_obs == returns.size
    assert np.isfinite(difference.difference)
    assert 0.0 <= difference.p_value <= 1.0


def test_benchmark_functions_require_matching_lengths() -> None:
    """A raw benchmark whose values and dates disagree is rejected."""
    prepared = mq.metrics(_returns(), dates=_dates(300), kind="returns")
    with pytest.raises(ValueError, match="length"):
        prepared.compare(_benchmark(200), benchmark_dates=_dates(300)).information_ratio()


def test_rolling_api_alignment_and_warmup() -> None:
    """Rolling functions return full-length arrays with a window warm-up."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    for name in (
        "rolling_sharpe",
        "rolling_sortino",
        "rolling_volatility",
        "rolling_downside_risk",
        "rolling_max_drawdown",
        "rolling_cagr",
    ):
        result = getattr(prepared, name)(60)
        assert result.shape == returns.shape
        assert np.isnan(result[:59]).all()
        assert np.isfinite(result[59:]).all()
    comparison = prepared.compare(benchmark)
    for name in (
        "rolling_beta",
        "rolling_alpha",
        "rolling_capture",
        "rolling_up_capture",
        "rolling_down_capture",
        "rolling_up_down_capture",
        "rolling_correlation",
        "rolling_excess_sharpe",
    ):
        result = getattr(comparison, name)(60)
        assert result.shape == returns.shape
        assert np.isnan(result[:59]).all()
    alpha, beta = prepared.compare(benchmark).rolling_alpha_beta(60)
    assert alpha.shape == returns.shape
    assert beta.shape == returns.shape
    assert np.isnan(alpha[:59]).all()
    assert np.isnan(beta[:59]).all()
    prices = np.cumprod(1.0 + returns) * 100.0
    price_prepared = mq.metrics(prices, dates=dates, kind="prices")
    price_drawdown = price_prepared.rolling_max_drawdown(60)
    assert price_drawdown.shape == returns.shape
    assert np.isnan(price_drawdown[:59]).all()


def test_benchmark_preparation_reraises_unrelated_errors() -> None:
    """An empty benchmark is rejected rather than silently aligned."""
    prepared = mq.metrics(_returns(), dates=_dates(300), kind="returns")
    with pytest.raises(ValueError, match="empty"):
        prepared.compare(np.array([])).capture()


def test_p0_benchmark_api_variants() -> None:
    """Tracking error, active premium, and M-squared variants reach the core."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")

    assert prepared.compare(benchmark_prepared).tracking_error(annualize=False) == pytest.approx(
        prepared.compare(benchmark_prepared).tracking_error() / np.sqrt(prepared.annualization)
    )
    assert prepared.compare(benchmark_prepared).active_premium(basis="arithmetic") != pytest.approx(
        prepared.compare(benchmark_prepared).active_premium()
    )

    standard = prepared.compare(benchmark_prepared).m_squared()
    assert prepared.compare(benchmark_prepared).m_squared(return_basis="mean") != pytest.approx(
        standard
    )
    assert prepared.compare(benchmark_prepared).m_squared(sortino=True) != pytest.approx(standard)
    assert prepared.compare(benchmark_prepared).m_squared(excess=True) != pytest.approx(standard)
    assert prepared.compare(benchmark_prepared).m_squared(
        excess=True, basis="arithmetic"
    ) != pytest.approx(prepared.compare(benchmark_prepared).m_squared(excess=True))


def test_minimum_track_record_length_api() -> None:
    """MinTRL returns a dataclass through both public names."""
    returns = _returns()
    prepared = mq.metrics(returns, dates=_dates(returns.size), kind="returns")
    result = prepared.minimum_track_record_length(benchmark_sharpe=-0.1)
    assert result == prepared.minimum_track_record_length(benchmark_sharpe=-0.1)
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
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    duration = prepared.drawdown().duration()
    assert isinstance(duration, mq.DrawdownDuration)
    assert duration.recovered is False
    assert duration.depth < 0.0
    assert duration.duration_days == 3.0
    assert 0.0 <= duration.recovery_fraction <= 1.0
    assert duration.peak < duration.trough <= dates[-1]

    rising = np.array([0.01, 0.01, 0.01])
    rising_prepared = mq.metrics(rising, dates=_dates(rising.size), kind="returns")
    assert rising_prepared.drawdown().duration() is None


def test_drawdown_ratio_and_kappa_api() -> None:
    """Pain/Sterling/Burke/Kappa methods delegate to core with prepared facts."""
    prices = np.array([100.0, 90.0, 50.0, 110.0, 105.0, 200.0])
    prepared = mq.metrics(prices, dates=_dates(prices.size), kind="prices")

    assert prepared.pain_index() == pytest.approx(core_metrics.pain_index(prepared.returns()))
    assert prepared.pain_ratio() == pytest.approx(
        core_metrics.pain_ratio(
            prepared.values,
            prepared.dates,
            kind="prices",
            annualization=prepared.annualization,
        )
    )
    # One deepest episode plus zero adjustment is CAGR over the max drawdown.
    sterling = prepared.sterling_ratio(largest_drawdowns=1, adjustment=0.0)
    assert sterling == pytest.approx(prepared.cagr() / abs(prepared.max_drawdown()))
    assert prepared.burke_ratio() == pytest.approx(
        core_metrics.burke_ratio(
            prepared.values,
            prepared.dates,
            kind="prices",
            annualization=prepared.annualization,
        )
    )
    assert prepared.kappa_ratio(order=2.0) == pytest.approx(prepared.sortino())
    assert np.isfinite(prepared.kappa_ratio())


def test_benchmark_p1_api() -> None:
    """Appraisal, decomposition, and bull/bear delegate to core benchmark."""
    bench = np.array([0.01, -0.01, 0.02, -0.02, 0.005, -0.005, 0.015, -0.015])
    resid = np.array([0.001, -0.001, 0.0005, -0.0005, 0.0, 0.0002, -0.0002, 0.0])
    asset = 0.001 + 1.5 * bench + resid
    dates = _dates(asset.size)
    prepared = mq.metrics(asset, dates=dates, kind="returns")
    comparison = prepared.compare(mq.metrics(bench, dates=dates, kind="returns"))

    assert comparison.appraisal_ratio() == pytest.approx(
        core_benchmark.appraisal_ratio(asset, bench)
    )
    decomposition = comparison.risk_decomposition()
    assert isinstance(decomposition, mq.RiskDecomposition)
    assert decomposition == core_benchmark.risk_decomposition(asset, bench)
    assert comparison.systematic_risk() == pytest.approx(decomposition.systematic_risk)
    assert comparison.specific_risk() == pytest.approx(decomposition.specific_risk)
    assert comparison.total_risk() == pytest.approx(decomposition.total_risk)
    assert comparison.bull_beta() == pytest.approx(comparison.up_alpha_beta()[1])
    assert comparison.bear_beta() == pytest.approx(comparison.down_alpha_beta()[1])
    assert comparison.timing_ratio() == pytest.approx(
        comparison.bull_beta() / comparison.bear_beta()
    )


def test_benchmark_alpha_deannualizes_scalar_rf() -> None:
    """Compare alpha treats Metrics.rf as annualized, not per-period.

    Regression: the annualized rate was fed verbatim to the core per-period
    regressions, compounding to an alpha near -1 at rf=5%.
    """
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns", rf=0.05)
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")
    comparison = prepared.compare(benchmark_prepared)
    per_period = (1.0 + 0.05) ** (1.0 / 252.0) - 1.0

    expected_alpha, expected_beta = core_benchmark.alpha_beta(
        returns, benchmark, risk_free=per_period, annualization=252.0
    )
    assert comparison.alpha_beta() == pytest.approx((expected_alpha, expected_beta))
    assert comparison.alpha() == pytest.approx(expected_alpha)
    assert comparison.appraisal_ratio() == pytest.approx(
        core_benchmark.appraisal_ratio(
            returns, benchmark, risk_free=per_period, annualization=252.0
        )
    )
    for name in ("up_alpha_beta", "down_alpha_beta"):
        core_fn = getattr(core_benchmark, name)
        assert getattr(comparison, name)() == pytest.approx(
            core_fn(returns, benchmark, risk_free=per_period, annualization=252.0)
        )


def test_rolling_alpha_uses_prepared_rf() -> None:
    """Rolling alpha defaults to the prepared annualized rf, deannualized."""
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns", rf=0.05)
    plain = mq.metrics(returns, dates=dates, kind="returns")
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")
    comparison = prepared.compare(benchmark_prepared)
    per_period = (1.0 + 0.05) ** (1.0 / 252.0) - 1.0

    rolling_alpha = comparison.rolling_alpha(60)
    alpha, _beta = comparison.rolling_alpha_beta(60)
    np.testing.assert_allclose(rolling_alpha, alpha, equal_nan=True)
    expected = core_rolling.rolling_alpha(
        returns,
        benchmark,
        60,
        risk_free=per_period,
        annualization=252.0,
    )
    np.testing.assert_allclose(rolling_alpha, expected, equal_nan=True)
    # An explicit annualized override on an rf=0 series matches the default.
    overridden = plain.compare(benchmark_prepared).rolling_alpha(60, risk_free=0.05)
    np.testing.assert_allclose(overridden, expected, equal_nan=True)


def test_benchmark_declared_returns_keep_their_semantics() -> None:
    """All-non-negative returns above 1 are not reinterpreted as prices.

    Regression: alignment re-derived the benchmark kind heuristically
    (``min >= 0 and max > 1`` looks like prices), silently pct-changing
    declared returns in both scalar and rolling benchmark metrics.
    """
    dates = _dates(10)
    strategy = np.array([0.02, -0.01, 0.03, 0.0, 0.01, -0.02, 0.04, 0.01, 0.0, 0.02])
    benchmark = np.array([1.5, 0.5, 2.0, 0.2, 0.3, 0.1, 0.4, 0.6, 0.2, 0.5])
    prepared = mq.metrics(strategy, dates=dates, kind="returns")
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")
    comparison = prepared.compare(benchmark_prepared)

    _alpha, expected_beta = core_benchmark.alpha_beta(strategy, benchmark)
    assert comparison.beta() == pytest.approx(expected_beta)
    expected_rolling = core_rolling.rolling_beta(strategy, benchmark, 5)
    np.testing.assert_allclose(comparison.rolling_beta(5), expected_rolling, equal_nan=True)
    # Scalar/rolling agreement at window == n (first valid rolling index).
    full_window = comparison.rolling_beta(strategy.size)
    assert full_window[-1] == pytest.approx(expected_beta)

    # A prices-kind benchmark still aligns through its derived returns.
    prices = np.cumprod(1.0 + benchmark) * 100.0
    price_benchmark = mq.metrics(prices, dates=dates, kind="prices")
    _alpha_p, expected_beta_p = core_benchmark.alpha_beta(strategy, price_benchmark.returns())
    assert prepared.compare(price_benchmark).beta() == pytest.approx(expected_beta_p)


def test_array_rf_compute_sweep_completes() -> None:
    """Array-rf series compute every registry metric (no wholesale failure).

    Regression: recovery_factor/serenity_index/ulcer_performance_index
    required a scalar rf and aborted ``to_dict()`` for series-rf objects.
    The series aggregates to its sum, matching the scalar-rf object.
    """
    returns = _returns()
    dates = _dates(returns.size)
    series_rf = np.full(returns.size, 0.05 / returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns", rf=series_rf)
    scalar = mq.metrics(returns, dates=dates, kind="returns", rf=0.05)

    result = prepared.compute(eager=True).to_dict()
    expected_keys = set(scalar.compute(eager=True).to_dict())
    assert set(result) == expected_keys
    for name in ("recovery_factor", "serenity_index", "ulcer_performance_index"):
        assert result[name] == pytest.approx(getattr(scalar, name)(), rel=1e-9, abs=1e-12)


def test_official_period_returns_family() -> None:
    """Official period-return methods mirror the core period primitives."""
    returns = _returns()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")

    monthly = prepared.monthly_returns()
    expected_monthly = core_periods.monthly_returns(returns, dates)
    np.testing.assert_allclose(monthly.values, expected_monthly.values, equal_nan=True)
    assert not monthly.values.flags.writeable

    quarterly = prepared.period_returns("quarter")
    expected_quarterly = core_periods.grouped_returns(returns, dates, "quarter")
    np.testing.assert_allclose(quarterly.values, expected_quarterly.values, equal_nan=True)

    yearly = prepared.yearly_returns(compounded=False)
    expected_yearly = core_periods.yearly_returns(returns, dates, compounded=False)
    np.testing.assert_allclose(yearly.values, expected_yearly.values, equal_nan=True)

    table = prepared.return_table()
    expected_table = core_periods.return_table(returns, dates)
    np.testing.assert_allclose(table.months, expected_table.months, equal_nan=True)
    np.testing.assert_allclose(table.ytd, expected_table.ytd, equal_nan=True)
    assert not table.months.flags.writeable

    lookback = prepared.lookback_returns()
    prices = np.cumprod(1.0 + returns) * 100.0
    expected_lookback = core_periods.lookback_returns(prices, dates)
    np.testing.assert_allclose(lookback.values, expected_lookback.values, equal_nan=True)
    assert lookback.labels == expected_lookback.labels
    assert not lookback.values.flags.writeable

    assert api_functions.period_returns(prepared, freq="year").values.shape == yearly.values.shape


def test_benchmark_rolling_matches_functions_layer() -> None:
    """BenchmarkMetrics rolling runs on stored alignment with identical values.

    Regression coverage for delegating to the core kernels directly instead
    of re-aligning per call: defaults (ddof, annualization, deannualized rf)
    must match the functions layer exactly.
    """
    returns = _returns()
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns", rf=0.03)
    benchmark_prepared = mq.metrics(benchmark, dates=dates, kind="returns")
    comparison = prepared.compare(benchmark_prepared)

    for name in (
        "rolling_beta",
        "rolling_alpha",
        "rolling_capture",
        "rolling_correlation",
        "rolling_excess_sharpe",
    ):
        np.testing.assert_allclose(
            getattr(comparison, name)(60),
            getattr(api_functions, name)(prepared, benchmark_prepared, 60),
            equal_nan=True,
        )
    alpha, beta = comparison.rolling_alpha_beta(60)
    expected_alpha, expected_beta = api_functions.rolling_alpha_beta(
        prepared, benchmark_prepared, 60
    )
    np.testing.assert_allclose(alpha, expected_alpha, equal_nan=True)
    np.testing.assert_allclose(beta, expected_beta, equal_nan=True)
    # Scalar accessors are memoized on the comparison object.
    assert comparison.alpha_beta() is comparison.alpha_beta()
    assert comparison.risk_decomposition() is comparison.risk_decomposition()
    assert comparison.alpha() == pytest.approx(comparison.alpha_beta()[0])


def test_inference_methods_honour_object_rf() -> None:
    """Inference defaults use the object's annualized rf, not zero.

    Regression: probabilistic_sharpe_ratio / minimum_track_record_length /
    deflated_sharpe_ratio / sharpe_confidence_interval defaulted rf to 0.0
    and ignored the configured ``Metrics.rf``.
    """
    returns = np.random.default_rng(3).normal(0.002, 0.01, 300)
    benchmark = _benchmark()
    dates = _dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns", rf=0.05)
    plain = mq.metrics(returns, dates=dates, kind="returns")

    assert prepared.probabilistic_sharpe_ratio() == pytest.approx(
        prepared.probabilistic_sharpe_ratio(risk_free_rate=0.05)
    )
    assert prepared.probabilistic_sharpe_ratio() != pytest.approx(
        plain.probabilistic_sharpe_ratio()
    )
    assert prepared.minimum_track_record_length().observations == pytest.approx(
        prepared.minimum_track_record_length(risk_free_rate=0.05).observations
    )
    assert prepared.sharpe_confidence_interval().sr_an == pytest.approx(
        prepared.sharpe_confidence_interval(risk_free=0.05).sr_an
    )
    assert prepared.sharpe_confidence_interval().sr_an != pytest.approx(
        plain.sharpe_confidence_interval().sr_an
    )
    trials = np.array([0.01, 0.02, 0.03, 0.04])
    assert prepared.deflated_sharpe_ratio(trials) == pytest.approx(
        prepared.deflated_sharpe_ratio(trials, risk_free_rate=0.05)
    )
    with pytest.raises(TypeError, match="scalar risk-free"):
        prepared.compare(mq.metrics(benchmark, dates=dates, kind="returns")).rolling_alpha(
            60, risk_free=np.array([0.01])
        )
