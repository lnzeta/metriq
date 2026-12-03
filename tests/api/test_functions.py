"""Canonical function contract tests: methods, conversions, and drawdowns."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest

import metriq as mq
from metriq.api.registry import METRIC_SPECS, MetricSpec
from metriq.core.drawdown import drawdown_episodes

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit


def _method_cases() -> list[tuple[str, Callable[[mq.Prepared], float]]]:
    """Return every scalar method paired with its canonical function."""
    return [
        ("cagr", lambda prepared: prepared.cagr()),
        ("mean", lambda prepared: prepared.mean()),
        ("volatility", lambda prepared: prepared.volatility()),
        ("sharpe", lambda prepared: prepared.sharpe()),
        ("sortino", lambda prepared: prepared.sortino()),
        ("calmar", lambda prepared: prepared.calmar()),
        ("max_drawdown", lambda prepared: prepared.max_drawdown()),
        ("total_return", lambda prepared: prepared.total_return()),
        ("skew", lambda prepared: prepared.skew()),
        ("kurtosis", lambda prepared: prepared.kurtosis()),
        ("best", lambda prepared: prepared.best()),
        ("worst", lambda prepared: prepared.worst()),
        ("win_rate", lambda prepared: prepared.win_rate()),
        ("profit_factor", lambda prepared: prepared.profit_factor()),
        ("var", lambda prepared: prepared.var()),
        ("cvar", lambda prepared: prepared.cvar()),
        ("downside_risk", lambda prepared: prepared.downside_risk()),
        ("stability", lambda prepared: prepared.stability()),
        ("evar", lambda prepared: prepared.evar()),
        ("edar", lambda prepared: prepared.edar()),
        ("dar", lambda prepared: prepared.dar()),
        ("cdar", lambda prepared: prepared.cdar()),
        ("gini", lambda prepared: prepared.gini()),
        ("mad", lambda prepared: prepared.mad()),
        ("entropic_risk", lambda prepared: prepared.entropic_risk()),
        ("first_lower_partial_moment", lambda prepared: prepared.first_lower_partial_moment()),
        ("fourth_lower_partial_moment", lambda prepared: prepared.fourth_lower_partial_moment()),
        ("probabilistic_sharpe_ratio", lambda prepared: prepared.probabilistic_sharpe_ratio()),
    ]


@pytest.mark.parametrize(("name", "method"), _method_cases())
def test_methods_equal_canonical_functions(
    prepared: mq.Prepared,
    name: str,
    method: Callable[[mq.Prepared], float],
) -> None:
    """Convenience methods and canonical functions share one implementation."""
    function = getattr(mq, name)
    assert method(prepared) == function(prepared)


@pytest.mark.parametrize(("name", "method"), _method_cases())
def test_raw_functions_match_prepared_functions(
    prices: np.ndarray,
    dates: np.ndarray,
    prepared: mq.Prepared,
    name: str,
    method: Callable[[mq.Prepared], float],
) -> None:
    """Canonical functions accept raw numpy data plus dates."""
    function = getattr(mq, name)
    assert function(prices, dates, kind="prices") == method(prepared)


def test_metric_names_match_registry() -> None:
    """The lazy namespace follows registry order exactly."""
    assert tuple(spec.name for spec in METRIC_SPECS) == mq.METRIC_NAMES


@pytest.mark.parametrize("spec", METRIC_SPECS, ids=lambda spec: spec.name)
def test_short_sample_results_are_documented(prepared: mq.Prepared, spec: MetricSpec) -> None:
    """Every metric returns its documented result on the canonical fixture."""
    value = spec.function(prepared)
    assert isinstance(value, float)
    if spec.short_sample == "nan":
        assert np.isnan(value)
    else:
        assert np.isfinite(value)


@pytest.mark.parametrize("spec", METRIC_SPECS, ids=lambda spec: spec.name)
def test_registry_method_matches_function(prepared: mq.Prepared, spec: MetricSpec) -> None:
    """Prepared methods and canonical functions share one implementation."""
    method = getattr(prepared, spec.name)
    np.testing.assert_allclose(method(), spec.function(prepared), equal_nan=True)


@pytest.mark.parametrize("spec", METRIC_SPECS, ids=lambda spec: spec.name)
def test_registry_function_accepts_raw(
    prices: np.ndarray,
    dates: np.ndarray,
    prepared: mq.Prepared,
    spec: MetricSpec,
) -> None:
    """Every registered function accepts raw values plus dates."""
    function = getattr(mq, spec.name)
    raw = function(prices, dates, kind="prices")
    expected = function(prepared)
    np.testing.assert_allclose(raw, expected, equal_nan=True)


def test_warmup_metrics_defined_on_long_fixture(long_prepared: mq.Prepared) -> None:
    """Lookback metrics become defined once enough history is available."""
    assert np.isfinite(long_prepared.anchored_cagr(years=1))
    assert np.isfinite(long_prepared.twelve_month_win_rate())
    assert np.isfinite(long_prepared.win_year_rate())


def test_prepared_function_ignores_dates_and_rejects_conflicts(prepared: mq.Prepared) -> None:
    """A prepared series keeps its own dates and kind."""
    with pytest.raises(TypeError, match="dates must not be supplied"):
        mq.cagr(prepared, dates=prepared.dates)
    with pytest.raises(ValueError, match="conflicts with the prepared kind"):
        mq.cagr(prepared, kind="returns")
    assert mq.cagr(prepared, kind="prices") == prepared.cagr()
    with pytest.raises(TypeError, match="name is fixed"):
        mq.cagr(prepared, name="other")


def test_function_annualization_override(prepared: mq.Prepared) -> None:
    """An explicit annualization overrides the prepared fact."""
    monthly = mq.volatility(prepared, annualization=12)
    expected = mq.volatility(
        mq.prepare(
            prepared.values,
            dates=prepared.dates,
            kind=prepared.kind,
            annualization=12,
        )
    )
    assert monthly == expected
    assert monthly != prepared.volatility()


def test_function_rf_override(prices: np.ndarray, dates: np.ndarray) -> None:
    """Prepared risk-free rates are the default; explicit rates override."""
    with_rf = mq.prepare(prices, dates=dates, kind="prices", rf=0.02)
    base = mq.prepare(prices, dates=dates, kind="prices")
    assert with_rf.sharpe() == mq.sharpe(with_rf)
    assert with_rf.sortino() == mq.sortino(with_rf)
    assert with_rf.sharpe() != base.sharpe()
    assert with_rf.sharpe(rf=0.0) == base.sharpe()
    assert mq.sharpe(with_rf, rf=0.03) == mq.sharpe(
        mq.prepare(prices, dates=dates, kind="prices", rf=0.03)
    )


def test_rf_series_is_subtracted_per_period(prices: np.ndarray, dates: np.ndarray) -> None:
    """A per-period risk-free series is aligned positionally with returns."""
    rf = np.linspace(0.0, 0.01, prices.size)
    prepared = mq.prepare(prices, dates=dates, kind="prices", rf=rf)
    excess = mq.to_excess_returns(prepared)
    np.testing.assert_allclose(excess, prepared.returns - rf, equal_nan=True)
    assert prepared.sharpe() == mq.sharpe(prepared)


def test_window_functions_cover_since_and_months(prepared: mq.Prepared) -> None:
    """Trailing-window options reach the core branches."""
    assert np.isfinite(mq.window_return(prepared, since="month"))
    assert np.isfinite(mq.window_return(prepared, since="year"))
    assert np.isfinite(mq.window_cagr(prepared, months=3))


def test_scalar_rf_metrics_reject_series(prepared: mq.Prepared) -> None:
    """Metrics whose core accepts only a scalar rf reject a per-period series."""
    rf = np.full(prepared.n_obs, 0.01)
    for name in ("recovery_factor", "serenity_index", "ulcer_performance_index"):
        with pytest.raises(TypeError, match="scalar risk-free"):
            getattr(mq, name)(prepared, rf=rf)


def test_annualize_false_returns_period_values(prepared: mq.Prepared) -> None:
    """Non-annualized variants divide out the annualization factors."""
    scale = np.sqrt(prepared.annualization)
    assert prepared.volatility(annualize=False) * scale == pytest.approx(prepared.volatility())
    assert prepared.mean(annualize=False) * prepared.annualization == pytest.approx(prepared.mean())


def test_best_worst_win_rate_with_period_frequency(prepared: mq.Prepared) -> None:
    """Period aggregation options reach the core unchanged."""
    assert prepared.best(freq="month") == mq.best(prepared, freq="month")
    assert prepared.worst(freq="month") == mq.worst(prepared, freq="month")
    assert prepared.win_rate(freq="month") == mq.win_rate(prepared, freq="month")


def test_compounded_total_return_for_returns() -> None:
    """Return inputs can compound or sum their observations."""
    returns = np.array([0.10, -0.05, 0.02])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03"],
        dtype="datetime64[ns]",
    )
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    assert prepared.total_return() == pytest.approx(np.prod(1.0 + returns) - 1.0)
    assert prepared.total_return(compounded=False) == pytest.approx(0.07)


def test_var_and_cvar_pass_parameters(prepared: mq.Prepared) -> None:
    """Confidence and method options are forwarded to the core."""
    assert prepared.var(confidence=0.99) == mq.var(prepared, confidence=0.99)
    assert prepared.cvar(confidence=0.99, method="historical") == mq.cvar(
        prepared, confidence=0.99, method="historical"
    )


def test_conversions_return_prepared_views(prepared: mq.Prepared) -> None:
    """Official conversions return the prepared arrays unchanged."""
    np.testing.assert_array_equal(mq.to_returns(prepared), prepared.returns)
    np.testing.assert_array_equal(mq.to_prices(prepared), prepared.prices)


def test_excess_conversion_handles_scalar_and_drop_first(
    prices: np.ndarray, dates: np.ndarray
) -> None:
    """Scalar risk-free rates are deannualized and drop_first masks the first row."""
    prepared = mq.prepare(prices, dates=dates, kind="prices", rf=0.02)
    rate = (1.0 + 0.02) ** (1.0 / prepared.annualization) - 1.0
    expected = prepared.returns - rate
    np.testing.assert_allclose(mq.to_excess_returns(prepared), expected, equal_nan=True)
    dropped = mq.to_excess_returns(prepared, drop_first=True)
    assert np.isnan(dropped[0])
    np.testing.assert_allclose(dropped[1:], expected[1:], equal_nan=True)


def test_drawdown_structure(prepared: mq.Prepared) -> None:
    """Drawdown exposes aligned series, episodes, details, and max drawdown."""
    result = prepared.drawdown()
    assert isinstance(result, mq.Drawdown)
    assert result.series.size == prepared.n_obs
    np.testing.assert_array_equal(result.dates, prepared.dates)
    np.testing.assert_allclose(result.series, mq.drawdown(prepared).series)
    observed = result.series[~np.isnan(result.series)]
    assert result.max_drawdown == float(observed.min())
    assert result.max_drawdown == prepared.max_drawdown()
    assert len(result) == len(result.episodes)
    assert len(result.details) == len(result.episodes)
    assert result.episodes.start.size == len(result)
    assert result.episodes.valley.size == len(result)
    assert result.episodes.end.size == len(result)
    assert result.episodes.length.size == len(result)
    for detail in result.details:
        assert detail.start <= detail.valley <= detail.end
        assert detail.length_days >= 0
        assert detail.length == detail.length_days
        assert detail.depth <= 0
        assert detail.clean_depth is None
    summary = result.summary
    assert summary is not None
    assert summary.max_drawdown == result.max_drawdown
    assert result.avg_drawdown == pytest.approx(np.mean(result.episodes.depth))
    assert result.avg_length_days == pytest.approx(np.mean(result.episodes.length))
    assert result.longest_length_days == float(np.max(result.episodes.length))
    assert np.isfinite(result.max_recovery_days)
    assert np.isfinite(result.longest_underwater_days)
    assert result.longest_underwater_days >= result.avg_underwater_days
    assert mq.avg_drawdown(prepared) == pytest.approx(result.avg_drawdown)
    assert mq.avg_drawdown_days(prepared) == pytest.approx(result.avg_length_days)


def test_drawdown_clean_depth_and_explicit_policies() -> None:
    """Episode policies and the explicit baseline expose their documented columns."""
    returns = np.array([-0.10, 0.05, -0.02, 0.03])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        dtype="datetime64[ns]",
    )
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    running_max = prepared.drawdown(include_clean_depth=True)
    explicit = prepared.drawdown(baseline="explicit", episode_policy="underwater")
    assert running_max.max_drawdown > -0.10
    assert explicit.max_drawdown == pytest.approx(-0.10)
    assert mq.max_drawdown(prepared, baseline="explicit") == pytest.approx(-0.10)
    assert all(detail.clean_depth is not None for detail in running_max.details)


def test_drawdown_without_episodes() -> None:
    """A monotonically rising series has no episodes and zero drawdown."""
    prices = np.array([100.0, 101.0, 102.0])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03"],
        dtype="datetime64[ns]",
    )
    prepared = mq.prepare(prices, dates=dates, kind="prices")
    result = prepared.drawdown()
    assert len(result) == 0
    assert result.details == ()
    assert result.max_drawdown == 0.0
    assert result.summary is None
    assert np.isnan(result.avg_drawdown)
    assert np.isnan(result.avg_length_days)
    assert np.isnan(result.longest_length_days)
    assert np.isnan(result.avg_time_to_trough_days)
    assert np.isnan(result.avg_recovery_days)
    assert np.isnan(result.avg_underwater_days)
    assert np.isnan(result.max_recovery_days)
    assert np.isnan(result.longest_underwater_days)
    assert result.duration is None
    assert np.isnan(mq.avg_drawdown(prepared))
    assert np.isnan(mq.avg_drawdown_days(prepared))


def test_metrics_requires_prepared() -> None:
    """The lazy namespace is only defined for prepared input."""
    with pytest.raises(TypeError, match="requires a Prepared instance"):
        mq.metrics(cast("mq.Prepared", [1.0, 2.0]))


def test_functions_accept_pandas_series_directly() -> None:
    """Raw pandas Series input reaches prepare's lazy boundary."""
    series = pd.Series(
        [100.0, 101.0, 99.0, 103.0],
        index=pd.date_range("2024-01-01", periods=4),
        name="NAV",
    )
    prepared = mq.prepare(series)
    assert mq.cagr(series) == prepared.cagr()
    assert mq.volatility(series) == prepared.volatility()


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
    assert drawdown.duration is None


def test_drawdown_aggregates_work_with_underwater_policy() -> None:
    """Recovery aggregates do not depend on the episode boundary policy."""
    returns = np.array([0.02, -0.04, -0.02, 0.05, 0.06, 0.01])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"],
        dtype="datetime64[ns]",
    )
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    recovery = prepared.drawdown(episode_policy="recovery")
    underwater = prepared.drawdown(episode_policy="underwater")
    assert np.isfinite(underwater.avg_recovery_days)
    assert underwater.avg_recovery_days == pytest.approx(recovery.avg_recovery_days)
    assert underwater.avg_underwater_days == pytest.approx(recovery.avg_underwater_days)
    assert underwater.max_recovery_days == pytest.approx(recovery.max_recovery_days)


def test_drawdown_duration_uses_calendar_days_with_gaps() -> None:
    """Drawdown duration is calendar-day based, not an observation count."""
    returns = np.array([0.01, -0.02, -0.03, 0.04])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-10", "2024-01-20"],
        dtype="datetime64[ns]",
    )
    prepared = mq.prepare(returns, dates=dates, kind="returns")
    duration = prepared.drawdown().duration
    assert duration is not None
    assert duration.duration_days == 19.0
    assert duration.peak == dates[0]
