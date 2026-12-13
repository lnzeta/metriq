"""Public method contract tests for the metrics object."""

from __future__ import annotations

import importlib
from typing import cast

import numpy as np
import pandas as pd
import pytest

import metriq as mq
from metriq.api import functions as internal_functions
from metriq.api.registry import METRIC_SPECS, MetricSpec
from metriq.core.drawdown import drawdown_episodes

metrics_module = importlib.import_module("metriq.api.metrics")

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("spec", METRIC_SPECS, ids=lambda spec: spec.name)
def test_short_sample_results_are_documented(prepared: mq.Metrics, spec: MetricSpec) -> None:
    """Every metric method returns its documented result on the fixture."""
    value = getattr(prepared, spec.name)()
    assert isinstance(value, float)
    if spec.short_sample == "nan":
        assert np.isnan(value)
    else:
        assert np.isfinite(value)


@pytest.mark.parametrize("spec", METRIC_SPECS, ids=lambda spec: spec.name)
def test_method_matches_registry_function(prepared: mq.Metrics, spec: MetricSpec) -> None:
    """Methods and the internal registry share one implementation."""
    method = getattr(prepared, spec.name)()
    function = spec.function(prepared)
    np.testing.assert_allclose(method, function, equal_nan=True)


@pytest.mark.parametrize("spec", METRIC_SPECS, ids=lambda spec: spec.name)
def test_factory_accepts_raw_values(
    prices: np.ndarray,
    dates: np.ndarray,
    prepared: mq.Metrics,
    spec: MetricSpec,
) -> None:
    """Raw values plus dates produce the same metrics as the fixture."""
    raw = mq.metrics(prices, dates=dates, kind="prices")
    np.testing.assert_allclose(
        getattr(raw, spec.name)(),  # type: ignore[attr-defined]
        getattr(prepared, spec.name)(),  # type: ignore[attr-defined]
        equal_nan=True,
    )


def test_metric_names_match_registry() -> None:
    """The public method surface follows registry order exactly."""
    assert tuple(spec.name for spec in METRIC_SPECS) == metrics_module.METRIC_NAMES


def test_warmup_metrics_defined_on_long_fixture(long_prepared: mq.Metrics) -> None:
    """Lookback metrics become defined once enough history is available."""
    assert np.isfinite(long_prepared.anchored_cagr(years=1))
    assert np.isfinite(long_prepared.twelve_month_win_rate())
    assert np.isfinite(long_prepared.win_year_rate())


def test_rf_default_and_override(prices: np.ndarray, dates: np.ndarray) -> None:
    """Prepared risk-free rates are the default; explicit rates override."""
    with_rf = mq.metrics(prices, dates=dates, kind="prices", rf=0.02)
    base = mq.metrics(prices, dates=dates, kind="prices")
    assert with_rf.sharpe() != base.sharpe()
    assert with_rf.sharpe(rf=0.0) == base.sharpe()
    assert (
        with_rf.sharpe(rf=0.03) == mq.metrics(prices, dates=dates, kind="prices", rf=0.03).sharpe()
    )


def test_rf_series_is_subtracted_per_period(prices: np.ndarray, dates: np.ndarray) -> None:
    """A per-period risk-free series is aligned positionally with returns."""
    rf = np.linspace(0.0, 0.01, prices.size)
    prepared = mq.metrics(prices, dates=dates, kind="prices", rf=rf)
    excess = prepared.excess_returns()
    np.testing.assert_allclose(excess, prepared.returns() - rf, equal_nan=True)
    overridden = prepared.excess_returns(rf=np.zeros(prepared.n_obs))
    np.testing.assert_allclose(overridden, prepared.returns(), equal_nan=True)


def test_window_methods_cover_since_and_months(prepared: mq.Metrics) -> None:
    """Trailing-window options reach the core branches."""
    assert np.isfinite(prepared.window_return(since="month"))
    assert np.isfinite(prepared.window_return(since="year"))
    assert np.isfinite(prepared.window_cagr(months=3))


def test_scalar_rf_metrics_aggregate_series(prepared: mq.Metrics) -> None:
    """Total-return metrics aggregate a per-period rf series by its sum."""
    rf = np.full(prepared.n_obs, 0.01)
    scalar = mq.metrics(
        prepared.values,
        dates=prepared.dates,
        kind=prepared.kind,
        rf=float(rf.sum()),
    )
    for name in ("recovery_factor", "serenity_index", "ulcer_performance_index"):
        assert getattr(prepared, name)(rf=rf) == pytest.approx(getattr(scalar, name)())


def test_annualize_false_returns_period_values(prepared: mq.Metrics) -> None:
    """Non-annualized variants divide out the annualization factors."""
    scale = np.sqrt(prepared.annualization)
    assert prepared.volatility(annualize=False) * scale == pytest.approx(prepared.volatility())
    assert prepared.mean(annualize=False) * prepared.annualization == pytest.approx(prepared.mean())


def test_period_frequency_options(prepared: mq.Metrics) -> None:
    """Period aggregation options reach the core unchanged."""
    assert np.isfinite(prepared.best(freq="month"))
    assert np.isfinite(prepared.worst(freq="month"))
    assert np.isfinite(prepared.win_rate(freq="month"))


def test_compounded_total_return_for_returns() -> None:
    """Return inputs can compound or sum their observations."""
    returns = np.array([0.10, -0.05, 0.02])
    dates = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    assert prepared.total_return() == pytest.approx(np.prod(1.0 + returns) - 1.0)
    assert prepared.total_return(compounded=False) == pytest.approx(0.07)


def test_var_and_cvar_options(prepared: mq.Metrics) -> None:
    """Confidence and method options are forwarded to the core."""
    assert np.isfinite(prepared.var(confidence=0.99))
    assert np.isfinite(prepared.cvar(confidence=0.99, method="historical"))


def test_data_views(prepared: mq.Metrics) -> None:
    """Validated inputs are attributes; calculated series are methods."""
    assert prepared.prices().shape == prepared.returns().shape
    assert prepared.dates.shape == prepared.values.shape  # noqa: PD011
    assert prepared.kind in {"prices", "returns"}
    assert prepared.annualization > 0
    assert np.isfinite(np.asarray(prepared.rf, dtype=np.float64)).all()
    assert prepared.name is None or isinstance(prepared.name, str)
    assert prepared.n_obs == len(prepared)
    assert np.shares_memory(prepared.prices(), prepared.values) or np.shares_memory(
        prepared.returns(), prepared.values
    )


def test_excess_conversion_handles_scalar_and_drop_first(
    prices: np.ndarray, dates: np.ndarray
) -> None:
    """Scalar risk-free rates are deannualized and drop_first masks the first row."""
    prepared = mq.metrics(prices, dates=dates, kind="prices", rf=0.02)
    rate = (1.0 + 0.02) ** (1.0 / prepared.annualization) - 1.0
    expected = prepared.returns() - rate
    np.testing.assert_allclose(prepared.excess_returns(), expected, equal_nan=True)
    dropped = prepared.excess_returns(drop_first=True)
    assert np.isnan(dropped[0])
    np.testing.assert_allclose(dropped[1:], expected[1:], equal_nan=True)


def test_drawdown_structure(prepared: mq.Metrics) -> None:
    """Drawdown exposes arrays as attributes and aggregates as methods."""
    result = prepared.drawdown()
    assert isinstance(result, mq.Drawdown)
    assert result.series.size == prepared.n_obs
    np.testing.assert_array_equal(result.dates, prepared.dates)
    observed = result.series[~np.isnan(result.series)]
    assert result.max_drawdown == float(observed.min())
    assert result.max_drawdown == prepared.max_drawdown()
    assert len(result) == len(result.episodes) == len(result.details())
    assert result.summary() is not None
    assert result.avg_drawdown() == pytest.approx(np.mean(result.episodes.depth))
    assert result.avg_length_days() == pytest.approx(np.mean(result.episodes.length))
    assert result.longest_length_days() == float(np.max(result.episodes.length))
    assert np.isfinite(result.max_recovery_days())
    assert np.isfinite(result.longest_underwater_days())
    assert result.longest_underwater_days() >= result.avg_underwater_days()


def test_drawdown_clean_depth_and_explicit_policies() -> None:
    """Episode policies and the explicit baseline expose their columns."""
    returns = np.array([-0.10, 0.05, -0.02, 0.03])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        dtype="datetime64[ns]",
    )
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    running_max = prepared.drawdown(include_clean_depth=True)
    explicit = prepared.drawdown(baseline="explicit", episode_policy="underwater")
    assert running_max.max_drawdown > -0.10
    assert explicit.max_drawdown == pytest.approx(-0.10)
    assert prepared.max_drawdown(baseline="explicit") == pytest.approx(-0.10)
    assert all(detail.clean_depth is not None for detail in running_max.details())


def test_drawdown_without_episodes() -> None:
    """A monotonically rising series has no episodes and zero drawdown."""
    prices = np.array([100.0, 101.0, 102.0])
    dates = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")
    prepared = mq.metrics(prices, dates=dates, kind="prices")
    result = prepared.drawdown()
    assert len(result) == 0
    assert result.details() == ()
    assert result.max_drawdown == 0.0
    assert result.summary() is None
    for aggregate in (
        result.avg_drawdown,
        result.avg_length_days,
        result.longest_length_days,
        result.avg_time_to_trough_days,
        result.avg_recovery_days,
        result.avg_underwater_days,
        result.max_recovery_days,
        result.longest_underwater_days,
    ):
        assert np.isnan(aggregate())


def test_empty_drawdown_duration_is_none() -> None:
    """A directly constructed empty Drawdown has no current duration."""
    empty = np.empty(0, dtype=np.float64)
    dates = np.empty(0, dtype="datetime64[ns]")
    episodes = drawdown_episodes(empty, dates)
    drawdown = mq.Drawdown(
        series=empty,
        dates=dates,
        episodes=episodes,
        max_drawdown=float("nan"),
    )
    assert drawdown.duration() is None


def test_drawdown_aggregates_work_with_underwater_policy() -> None:
    """Recovery aggregates do not depend on the episode boundary policy."""
    returns = np.array([0.02, -0.04, -0.02, 0.05, 0.06, 0.01])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"],
        dtype="datetime64[ns]",
    )
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    recovery = prepared.drawdown(episode_policy="recovery")
    underwater = prepared.drawdown(episode_policy="underwater")
    assert np.isfinite(underwater.avg_recovery_days())
    assert underwater.avg_recovery_days() == pytest.approx(recovery.avg_recovery_days())
    assert underwater.avg_underwater_days() == pytest.approx(recovery.avg_underwater_days())
    assert underwater.max_recovery_days() == pytest.approx(recovery.max_recovery_days())


def test_drawdown_duration_uses_calendar_days_with_gaps() -> None:
    """Drawdown duration is calendar-day based, not an observation count."""
    returns = np.array([0.01, -0.02, -0.03, 0.04])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-10", "2024-01-20"],
        dtype="datetime64[ns]",
    )
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    duration = prepared.drawdown().duration()
    assert duration is not None
    assert duration.duration_days == 19.0
    assert duration.peak == dates[0]


def test_factory_accepts_pandas_series_directly() -> None:
    """Raw pandas Series input reaches the factory's lazy boundary."""
    series = pd.Series(
        [100.0, 101.0, 99.0, 103.0],
        index=pd.date_range("2024-01-01", periods=4),
        name="NAV",
    )
    prepared = mq.metrics(series)
    assert prepared.cagr() == mq.metrics(series).cagr()
    assert prepared.name == "NAV"


def test_internal_resolvers_cover_raw_and_invalid_inputs(prepared: mq.Metrics) -> None:
    """Internal wrappers reject non-Metrics metric input and prepare raw benchmarks."""
    with pytest.raises(TypeError, match="expected a Metrics instance"):
        internal_functions.sharpe(np.array([1.0, 2.0]))
    raw = np.linspace(0.0, 0.01, prepared.n_obs)
    fallback = internal_functions.rolling_capture(prepared, raw, 5)
    explicit = internal_functions.rolling_capture(
        prepared, raw, 5, benchmark_dates=prepared.dates, benchmark_kind="returns"
    )
    np.testing.assert_allclose(fallback, explicit, equal_nan=True)


def test_functions_validate_and_honour_instance_overrides(prepared: mq.Metrics) -> None:
    """Supplied dates/kind must match; annualization override is honoured.

    Regression: ``_resolve`` silently discarded dates/kind/annualization/name.
    """
    base = internal_functions.sharpe(prepared)
    overridden = internal_functions.sharpe(prepared, annualization=999.0)
    assert overridden == pytest.approx(base * np.sqrt(999.0 / prepared.annualization))
    assert internal_functions.sharpe(prepared, dates=prepared.dates) == pytest.approx(base)
    assert internal_functions.sharpe(prepared, kind=prepared.kind) == pytest.approx(base)
    assert internal_functions.sharpe(prepared, name="other") == pytest.approx(base)
    shifted = prepared.dates + np.timedelta64(1, "D")
    with pytest.raises(ValueError, match="dates do not match"):
        internal_functions.sharpe(prepared, dates=shifted)
    other_kind = "returns" if prepared.kind == "prices" else "prices"
    with pytest.raises(ValueError, match="does not match"):
        internal_functions.sharpe(prepared, kind=other_kind)
    with pytest.raises(ValueError, match="kind must be"):
        internal_functions.sharpe(prepared, kind="bogus")


def test_functions_reject_tz_aware_dates(prepared: mq.Metrics) -> None:
    """Timezone-aware supplied dates are rejected before normalization."""
    tz_dates = pd.date_range("2024-01-01", periods=prepared.n_obs, tz="UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        internal_functions.sharpe(prepared, dates=tz_dates)


def test_rolling_capture_wrappers_direct(prepared: mq.Metrics) -> None:
    """Functions-layer capture wrappers compute trailing values directly."""
    raw = np.linspace(0.0, 0.01, prepared.n_obs)
    for name in ("rolling_up_capture", "rolling_down_capture", "rolling_up_down_capture"):
        result = getattr(internal_functions, name)(prepared, raw, 3)
        # Alignment drops the leading NaN return and zero-benchmark head.
        assert result.shape == (prepared.n_obs - 2,)


def test_aggregate_rf_rejects_wrong_length(prepared: mq.Metrics) -> None:
    """A series rf override must align with the prepared series length."""
    with pytest.raises(ValueError, match="rf length"):
        internal_functions.recovery_factor(prepared, rf=np.array([0.01, 0.02]))


def test_aggregate_rf_length_guard(prepared: mq.Metrics) -> None:
    """The aggregate helper itself rejects misaligned series inputs."""
    with pytest.raises(ValueError, match="rf length"):
        internal_functions._aggregate_rf(prepared, np.array([0.01, 0.02]))


def test_rolling_alpha_beta_rejects_array_rf_override(prepared: mq.Metrics) -> None:
    """Array rf overrides for rolling alpha are scalar-only TypeErrors."""
    raw = np.linspace(0.0, 0.01, prepared.n_obs)
    with pytest.raises(TypeError, match="scalar risk-free"):
        internal_functions.rolling_alpha_beta(
            prepared, raw, 3, risk_free=cast("float", np.array([0.01]))
        )


def test_internal_resolver_reraises_unrelated_benchmark_errors(prepared: mq.Metrics) -> None:
    """A benchmark error unrelated to missing dates is propagated."""
    with pytest.raises(ValueError, match="length"):
        internal_functions.rolling_capture(
            prepared,
            np.array([0.01, 0.02]),
            5,
            benchmark_dates=prepared.dates,
            benchmark_kind="returns",
        )


def test_internal_resolver_reraises_undated_benchmark_errors(prepared: mq.Metrics) -> None:
    """An undated benchmark with an unrelated error is propagated."""
    with pytest.raises(ValueError, match="empty"):
        internal_functions.rolling_capture(prepared, np.array([]), 5)
