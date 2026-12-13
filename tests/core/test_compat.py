"""Tests for the compatibility return, drawdown, and alignment primitives."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from metriq.core.drawdown import (
    auto_drawdown_series,
    auto_max_drawdown,
    drawdown_episodes,
    drawdown_summary,
)
from metriq.core.periods import (
    align_benchmark_returns,
    component_returns,
    prepare_benchmark_returns,
)
from metriq.core.returns import (
    as_lenient_values,
    deannualize_rates,
    looks_like_prices,
    looks_like_returns,
    prepare_returns,
)

pytestmark = pytest.mark.unit


def test_lenient_values_and_detection() -> None:
    """Infinity is mapped to NaN and automatic detection uses observed values."""
    values = as_lenient_values([1.0, np.inf, -np.inf, np.nan])
    assert np.isnan(values[1:]).all()
    assert looks_like_returns([0.01, -0.02])
    assert not looks_like_returns([100.0, 101.0])
    assert looks_like_returns([0.2, 0.3])
    assert not looks_like_returns([np.nan])
    assert looks_like_prices([100.0, 101.0])
    assert looks_like_prices([0.0, 2.0])
    assert not looks_like_prices([-1.0, 2.0])
    assert not looks_like_prices([np.nan])
    with pytest.raises(ValueError, match="1D"):
        as_lenient_values([[1.0]])
    with pytest.raises(TypeError, match="dtype"):
        as_lenient_values(["a"])


def test_prepare_returns_converts_only_price_like_samples() -> None:
    """Price-like input is converted; return-like input passes through."""
    assert prepare_returns([0.01, 0.02]) == pytest.approx([0.01, 0.02])
    prices = np.array([100.0, 110.0, 99.0])
    converted_prices = prepare_returns(prices)
    assert np.isnan(converted_prices[0])
    assert converted_prices[1:] == pytest.approx([0.10, -0.10])
    assert np.isnan(prepare_returns([100.0])[0])
    converted = prepare_returns([0.0, 1.0, 2.0])
    assert np.isnan(converted[0])
    assert np.isnan(prepare_returns([0.01, np.inf, 0.02])[1])
    assert prepare_returns([0.01, 0.02], apply_rf=False) == pytest.approx([0.01, 0.02])


def test_prepare_returns_applies_scalar_and_array_rates() -> None:
    """A scalar rate is deannualized; an array is treated as per-period."""
    values = np.array([0.01, 0.02, 0.03])
    daily = (1.025) ** (1.0 / 252.0) - 1.0
    assert prepare_returns(values, 0.025, 252) == pytest.approx(values - daily)
    rates = np.array([0.001, 0.002, 0.003])
    assert prepare_returns(values, rates) == pytest.approx(values - rates)
    assert prepare_returns(values, 0.025, 252, apply_rf=False) == pytest.approx(values)
    with pytest.raises(ValueError, match="annualization"):
        prepare_returns(values, 0.025)


def test_auto_drawdown_detection_and_empty_edges() -> None:
    """Auto drawdown reads returns or prices and reports an empty maximum as zero."""
    returns = np.array([0.10, -0.20, 0.05])
    assert auto_drawdown_series(returns) == pytest.approx([0.0, -0.2, 0.924 / 1.1 - 1.0])
    prices = np.array([100.0, 90.0, 95.0])
    assert auto_drawdown_series(prices) == pytest.approx([0.0, -0.1, -0.05])
    assert auto_drawdown_series([]).size == 0
    assert auto_max_drawdown([]) == 0.0
    assert auto_max_drawdown(prices) == pytest.approx(-0.1)
    assert auto_drawdown_series([0.01, np.inf])[1] == 0.0


def test_drawdown_episodes_require_transition() -> None:
    """The transition policy drops episodes when no drawdown follows a high."""
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        dtype="datetime64[D]",
    )
    starts_underwater = np.array([-0.1, -0.05, 0.0, -0.2])
    default = drawdown_episodes(starts_underwater, dates, policy="underwater")
    required = drawdown_episodes(
        starts_underwater, dates, policy="underwater", require_transition=True
    )
    assert len(default) == len(required) == 2
    never_recovers = np.array([-0.1, -0.05, -0.2, -0.3])
    assert len(drawdown_episodes(never_recovers, dates, policy="underwater")) == 1
    assert (
        len(drawdown_episodes(never_recovers, dates, policy="underwater", require_transition=True))
        == 0
    )


def test_deannualize_rates() -> None:
    """Annualized rate arrays convert to per-period rates."""
    rates = np.array([0.0, 0.025])
    assert deannualize_rates(rates, 252) == pytest.approx((1.0 + rates) ** (1.0 / 252.0) - 1.0)
    with pytest.raises(ValueError, match="annualization"):
        deannualize_rates(rates, 0)


def test_drawdown_summary() -> None:
    """Drawdown summaries expose the deepest episode and aggregate durations."""
    dates = np.array(
        [
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
        ],
        dtype="datetime64[D]",
    )
    drawdown = np.array([0.0, -0.1, 0.0, -0.2, -0.05, 0.0])
    episodes = drawdown_episodes(drawdown, dates, policy="underwater")
    summary = drawdown_summary(episodes)
    assert summary is not None
    assert summary.max_drawdown == pytest.approx(-0.2)
    assert summary.valley.astype("datetime64[D]") == np.datetime64("2024-01-04")
    assert summary.longest_days == 2
    assert summary.avg_drawdown == pytest.approx(-0.15)
    assert summary.avg_days == 2
    empty = drawdown_episodes(np.zeros(6), dates, policy="underwater")
    assert drawdown_summary(empty) is None


def test_component_returns() -> None:
    """Component aggregation groups by month-of-year, quarter, or year."""
    dates = np.array(
        [
            "2023-01-31",
            "2023-02-28",
            "2023-04-28",
            "2024-01-31",
            "2024-02-29",
        ],
        dtype="datetime64[D]",
    )
    values = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    monthly = component_returns(values, dates, component="month")
    assert monthly == pytest.approx([0.01 * 1.04 + 0.04, 0.02 * 1.05 + 0.05, 0.03])
    quarterly = component_returns(values, dates, component="quarter")
    assert quarterly == pytest.approx([1.01 * 1.02 * 1.04 * 1.05 - 1.0, 0.03])
    yearly = component_returns(values, dates, component="year")
    assert yearly == pytest.approx(
        [
            1.01 * 1.02 * 1.03 - 1.0,
            1.04 * 1.05 - 1.0,
        ]
    )
    assert component_returns(values, dates, component="month", compounded=False) == pytest.approx(
        [0.05, 0.07, 0.03]
    )
    assert component_returns([], np.array([], dtype="datetime64[D]")).size == 0
    with pytest.raises(ValueError, match="component"):
        component_returns(values, dates, component=cast("Any", "week"))


def test_align_benchmark_without_benchmark() -> None:
    """Missing strategy observations are dropped only when matching dates."""
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    values = np.array([0.01, np.nan, 0.02, 0.03])
    aligned = align_benchmark_returns(values, dates)
    assert aligned.values == pytest.approx([0.01, 0.02, 0.03])
    assert np.array_equal(aligned.dates, np.delete(dates, 1).astype("datetime64[ns]"))
    assert aligned.benchmark is None
    raw = align_benchmark_returns(values, dates, match_dates=False)
    assert np.isnan(raw.values[1])


def test_align_benchmark_same_dates() -> None:
    """A benchmark on the strategy dates is aligned at the first non-zero pair."""
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    strategy = np.array([0.0, 0.01, -0.02, 0.03])
    benchmark = np.array([0.0, 0.0, 0.02, -0.01])
    aligned = align_benchmark_returns(strategy, dates, benchmark, dates)
    assert aligned.dates[0].astype("datetime64[D]") == np.datetime64("2024-01-03")
    assert aligned.values == pytest.approx([-0.02, 0.03])
    assert aligned.benchmark == pytest.approx([0.02, -0.01])
    with pytest.raises(ValueError, match="benchmark dates"):
        align_benchmark_returns(strategy, dates, benchmark)


def test_align_benchmark_from_returns_keeps_values() -> None:
    """Declared returns are not pct-changed even when they look like prices."""
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    strategy = np.array([0.01, -0.02, 0.03, 0.04])
    benchmark = np.array([1.5, 0.5, 2.0, 0.2])
    aligned = align_benchmark_returns(strategy, dates, benchmark, dates, from_returns=True)
    assert aligned.benchmark is not None
    assert aligned.benchmark == pytest.approx(benchmark)


def test_align_benchmark_reindexes_missing_dates() -> None:
    """Benchmark values missing from a strategy date become NaN."""
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    strategy = np.array([0.01, 0.02, 0.03, 0.04])
    benchmark = np.array([0.005, np.nan, 0.01, 0.02])
    aligned = align_benchmark_returns(strategy, dates, benchmark, dates, match_dates=False)
    assert aligned.benchmark is not None
    assert np.isnan(aligned.benchmark[1])
    assert aligned.benchmark[[0, 2, 3]] == pytest.approx([0.005, 0.01, 0.02])


def test_align_benchmark_realigns_sparse_dates() -> None:
    """A sparse benchmark is rebuilt through a daily price index."""
    dates = np.arange("2024-01-01", "2024-01-08", dtype="datetime64[D]")
    benchmark_dates = np.array(["2024-01-01", "2024-01-04", "2024-01-07"], dtype="datetime64[D]")
    strategy = np.full(dates.size, 0.01)
    benchmark = np.array([0.01, 0.02, 0.03])
    aligned = align_benchmark_returns(strategy, dates, benchmark, benchmark_dates)
    assert aligned.benchmark is not None
    assert aligned.dates.size == 6
    prepared, prepared_dates = prepare_benchmark_returns(benchmark, benchmark_dates, dates)
    assert prepared.size == dates.size
    assert np.array_equal(prepared_dates, dates.astype("datetime64[ns]"))
    assert aligned.benchmark == pytest.approx(prepared[1:])


def test_align_benchmark_edge_errors_and_empty_period() -> None:
    """Empty benchmark periods and empty benchmarks are handled explicitly."""
    dates = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    empty_dates = np.array([], dtype="datetime64[D]")
    prepared, prepared_dates = prepare_benchmark_returns([], empty_dates, empty_dates)
    assert (prepared.size, prepared_dates.size) == (0, 0)
    no_period, no_period_dates = prepare_benchmark_returns([0.01], dates[:1], empty_dates)
    assert (no_period.size, no_period_dates.size) == (0, 0)
    no_dates, only_dates = prepare_benchmark_returns([], empty_dates, dates)
    assert no_dates.size == dates.size
    assert np.array_equal(only_dates, dates.astype("datetime64[ns]"))
    single, single_dates = prepare_benchmark_returns([0.01], dates[:1], dates[1:2])
    assert single.size == 1
    assert single_dates.size == 1
    with pytest.raises(ValueError, match="no observations"):
        align_benchmark_returns([0.01, 0.02], dates, [np.nan, np.nan], dates)
    aligned = align_benchmark_returns(
        [0.01, 0.02], dates, [np.nan, np.nan], dates, match_dates=False
    )
    assert aligned.benchmark is not None
    assert np.isnan(aligned.benchmark).all()
