"""Benchmark-relative metric tests with hand-computed expected values."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from metriq.core.benchmark import (
    BattingAverage,
    active_premium,
    alpha_beta,
    batting_average,
    beta_fragility_heuristic,
    bull_beta,
    capture,
    down_alpha_beta,
    down_capture,
    downside_risk,
    excess_sharpe,
    m_squared,
    stability_of_timeseries,
    tracking_error,
    up_alpha_beta,
    up_capture,
    up_down_capture,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_ANNUALIZATION = 252.0
_NAN = float("nan")


def test_capture_and_bull_beta_exclude_zero_benchmark_periods() -> None:
    """Zero benchmark periods belong to neither up nor down regimes.

    Upstream conditioning is strict (``> 0`` / ``< 0``); a flat benchmark
    period must not enter the up-market subset.
    """
    returns = np.array([0.05, 0.005, -0.01, 0.03])
    benchmark = np.array([0.0, 0.01, -0.02, 0.005])
    growth_returns = float(np.prod(1.0 + returns[[1, 3]]))
    growth_benchmark = float(np.prod(1.0 + benchmark[[1, 3]]))
    expected_up = (growth_returns ** (_ANNUALIZATION / 2) - 1.0) / (
        growth_benchmark ** (_ANNUALIZATION / 2) - 1.0
    )
    assert up_capture(returns, benchmark) == pytest.approx(expected_up)
    assert bull_beta(returns, benchmark) == pytest.approx(
        alpha_beta(returns[[1, 3]], benchmark[[1, 3]])[1]
    )
    batting = batting_average(returns, benchmark)
    # Shares of positive active return (overall / up bench>0 / down bench<0).
    assert batting.overall == pytest.approx(0.75)
    assert batting.up_market == pytest.approx(0.5)
    assert batting.down_market == pytest.approx(1.0)


def test_downside_risk_hand_computed() -> None:
    returns = np.array([0.01, -0.02, -0.01, 0.04])
    expected = math.sqrt(0.000125)
    assert downside_risk(returns, annualize=False) == pytest.approx(expected)
    assert downside_risk(returns, annualization=_ANNUALIZATION) == pytest.approx(
        expected * math.sqrt(_ANNUALIZATION)
    )


def test_downside_risk_includes_upside_observations() -> None:
    assert downside_risk(np.array([0.01, 0.02, 0.03]), annualize=False) == 0.0


def test_downside_risk_honors_required_return() -> None:
    returns = np.array([0.01, 0.02])
    expected = math.sqrt((0.005**2 + 0.0**2) / 2.0)
    assert downside_risk(returns, 0.015, annualize=False) == pytest.approx(expected)


def test_downside_risk_skips_missing_values() -> None:
    returns = np.array([0.02, _NAN, -0.01, -0.03, _NAN])
    expected = math.sqrt((0.0001 + 0.0009) / 3.0)
    assert downside_risk(returns, annualize=False) == pytest.approx(expected)


def test_stability_of_timeseries_linear_cumulative_log_returns() -> None:
    returns = np.array([0.01, 0.01, 0.01, 0.01])
    assert stability_of_timeseries(returns) == pytest.approx(1.0)


def test_stability_of_timeseries_hand_computed() -> None:
    returns = np.expm1(np.array([1.0, 1.0, 2.0]))
    assert stability_of_timeseries(returns) == pytest.approx(27.0 / 28.0)


def test_stability_of_timeseries_requires_nonconstant_series() -> None:
    assert math.isnan(stability_of_timeseries(np.array([0.0, 0.0])))


def test_stability_of_timeseries_skips_missing_values() -> None:
    returns = np.array([0.01, _NAN, 0.01, 0.01])
    assert stability_of_timeseries(returns) == pytest.approx(1.0)


def test_stability_of_timeseries_short_samples() -> None:
    assert math.isnan(stability_of_timeseries(np.array([0.01])))
    assert math.isnan(stability_of_timeseries(np.array([_NAN, _NAN])))


def test_capture_hand_computed() -> None:
    returns = np.array([0.10, 0.10])
    benchmark = np.array([0.05, 0.05])
    assert capture(returns, benchmark, annualization=2.0) == pytest.approx(0.21 / 0.1025)


def test_capture_aligns_paired_observations() -> None:
    returns = np.array([0.10, _NAN, 0.10])
    benchmark = np.array([0.05, 0.50, 0.05])
    assert capture(returns, benchmark, annualization=2.0) == pytest.approx(0.21 / 0.1025)


def test_up_and_down_capture_hand_computed() -> None:
    returns = np.array([0.10, -0.06, 0.10])
    benchmark = np.array([0.05, -0.03, 0.05])
    up = 0.21 / 0.1025
    down = (-0.1164) / (-0.0591)
    assert up_capture(returns, benchmark, annualization=2.0) == pytest.approx(up)
    assert down_capture(returns, benchmark, annualization=2.0) == pytest.approx(down)
    assert up_down_capture(returns, benchmark, annualization=2.0) == pytest.approx(up / down)


def test_capture_subsets_exclude_zero_benchmark() -> None:
    returns = np.array([0.10, -0.02])
    benchmark = np.array([0.0, -0.01])
    assert math.isnan(up_capture(returns, benchmark, annualization=2.0))
    assert down_capture(returns, benchmark, annualization=2.0) == pytest.approx(
        (-0.0396) / (-0.0199)
    )


def test_empty_benchmark_subset_yields_nan() -> None:
    returns = np.array([0.10, 0.20])
    benchmark = np.array([0.01, 0.02])
    assert math.isnan(down_capture(returns, benchmark))
    assert math.isnan(up_down_capture(returns, benchmark))


def test_batting_average_hand_computed() -> None:
    returns = np.array([0.02, -0.01, 0.03, -0.02])
    benchmark = np.array([0.01, -0.02, 0.02, -0.01])
    result = batting_average(returns, benchmark)
    assert result.overall == pytest.approx(0.75)
    assert result.up_market == pytest.approx(1.0)
    assert result.down_market == pytest.approx(0.5)


def test_batting_average_empty_subset_is_nan() -> None:
    result = batting_average(np.array([0.10, 0.20]), np.array([0.01, 0.02]))
    assert isinstance(result, BattingAverage)
    assert result.up_market == pytest.approx(1.0)
    assert math.isnan(result.down_market)


def test_batting_average_skips_missing_pairs() -> None:
    returns = np.array([0.02, _NAN, 0.03])
    benchmark = np.array([0.01, 0.02, _NAN])
    result = batting_average(returns, benchmark)
    assert result.overall == pytest.approx(1.0)


def test_excess_sharpe_hand_computed() -> None:
    returns = np.array([0.02, 0.00, 0.03])
    benchmark = np.array([0.01, 0.01, 0.01])
    active = np.array([0.01, -0.01, 0.02])
    expected = float(active.mean() / active.std(ddof=1))
    assert excess_sharpe(returns, benchmark) == pytest.approx(expected)


def test_excess_sharpe_is_per_period() -> None:
    assert excess_sharpe(np.array([0.02, 0.04]), np.array([0.01, 0.01])) == pytest.approx(
        0.02 / math.sqrt(0.0002)
    )


def test_excess_sharpe_undefined_cases() -> None:
    assert math.isnan(excess_sharpe(np.array([0.01]), np.array([0.0])))
    assert math.isnan(excess_sharpe(np.array([0.02, 0.03]), np.array([0.02, 0.03])))
    assert math.isnan(excess_sharpe(np.array([0.50, 0.50]), np.array([0.25, 0.25])))


def test_alpha_beta_geometric_hand_computed() -> None:
    returns = np.array([0.02, 0.03, 0.01, 0.04])
    benchmark = np.array([0.01, 0.02, 0.00, 0.03])
    alpha, beta = alpha_beta(returns, benchmark, annualization=_ANNUALIZATION)
    assert beta == pytest.approx(1.0)
    assert alpha == pytest.approx(1.01**_ANNUALIZATION - 1.0)


def test_alpha_beta_arithmetic_hand_computed() -> None:
    returns = np.array([0.02, 0.03, 0.01, 0.04])
    benchmark = np.array([0.01, 0.02, 0.00, 0.03])
    alpha, beta = alpha_beta(
        returns,
        benchmark,
        annualization=_ANNUALIZATION,
        alpha_basis="arithmetic",
    )
    assert beta == pytest.approx(1.0)
    assert alpha == pytest.approx(0.01 * _ANNUALIZATION)


def test_alpha_beta_subtracts_risk_free_from_both_series() -> None:
    returns = np.array([0.02, 0.03, 0.01, 0.04])
    benchmark = np.array([0.01, 0.02, 0.00, 0.03])
    alpha, beta = alpha_beta(
        returns,
        benchmark,
        risk_free=0.005,
        annualization=_ANNUALIZATION,
    )
    assert beta == pytest.approx(1.0)
    assert alpha == pytest.approx(1.01**_ANNUALIZATION - 1.0)


def test_alpha_beta_ddof_scales_covariance_consistently() -> None:
    returns = np.array([0.02, 0.03, 0.01, 0.04])
    benchmark = np.array([0.01, 0.02, 0.00, 0.03])
    _, beta_zero = alpha_beta(returns, benchmark, ddof=0)
    _, beta_one = alpha_beta(returns, benchmark, ddof=1)
    assert beta_zero == pytest.approx(beta_one)


def test_alpha_beta_undefined_cases() -> None:
    alpha, beta = alpha_beta(np.array([0.01]), np.array([0.01]))
    assert math.isnan(alpha)
    assert math.isnan(beta)
    alpha, beta = alpha_beta(np.array([0.01, 0.02]), np.array([0.01, 0.01]))
    assert math.isnan(alpha)
    assert math.isnan(beta)


def test_alpha_beta_rejects_invalid_options() -> None:
    with pytest.raises(ValueError, match="alpha_basis"):
        alpha_beta(np.array([0.01, 0.02]), np.array([0.01, 0.02]), alpha_basis="other")
    with pytest.raises(ValueError, match="annualization"):
        alpha_beta(np.array([0.01, 0.02]), np.array([0.01, 0.02]), annualization=0.0)


def test_up_and_down_alpha_beta_match_subset_computation() -> None:
    returns = np.array([0.02, 0.05, -0.01, 0.03])
    benchmark = np.array([0.01, -0.02, -0.03, 0.02])
    up = alpha_beta(returns[[0, 3]], benchmark[[0, 3]], annualization=2.0)
    down = alpha_beta(returns[[1, 2]], benchmark[[1, 2]], annualization=2.0)
    assert up_alpha_beta(returns, benchmark, annualization=2.0) == pytest.approx(up)
    assert down_alpha_beta(returns, benchmark, annualization=2.0) == pytest.approx(down)


def test_up_alpha_beta_excludes_zero_benchmark() -> None:
    returns = np.array([0.02, 0.04, 0.01, -0.01])
    benchmark = np.array([0.0, 0.01, 0.005, -0.02])
    expected = alpha_beta(returns[[1, 2]], benchmark[[1, 2]], annualization=2.0)
    assert up_alpha_beta(returns, benchmark, annualization=2.0) == pytest.approx(expected)


def test_beta_fragility_heuristic_hand_computed() -> None:
    returns = np.array([30.0, 0.0, 5.0])
    benchmark = np.array([3.0, 0.0, 1.0])
    assert beta_fragility_heuristic(returns, benchmark) == pytest.approx(5.0)


def test_beta_fragility_heuristic_sorts_pairs_and_skips_nan() -> None:
    returns = np.array([30.0, _NAN, 0.0, 5.0])
    benchmark = np.array([3.0, 2.0, 0.0, 1.0])
    assert beta_fragility_heuristic(returns, benchmark) == pytest.approx(5.0)


def test_beta_fragility_heuristic_short_samples() -> None:
    assert math.isnan(beta_fragility_heuristic(np.array([0.01, 0.02]), np.array([0.0, 0.01])))
    assert math.isnan(beta_fragility_heuristic(np.array([_NAN, _NAN]), np.array([_NAN, _NAN])))


@pytest.mark.parametrize("func", [downside_risk, stability_of_timeseries])
def test_single_input_empty_and_all_nan(func: Callable[..., float]) -> None:
    empty = np.array([], dtype=np.float64)
    all_nan = np.array([_NAN, _NAN])
    assert math.isnan(func(empty))
    assert math.isnan(func(all_nan))


@pytest.mark.parametrize(
    "func",
    [
        capture,
        up_capture,
        down_capture,
        up_down_capture,
        excess_sharpe,
        beta_fragility_heuristic,
    ],
)
def test_two_input_empty(func: Callable[..., float]) -> None:
    empty = np.array([], dtype=np.float64)
    assert math.isnan(func(empty, empty))


@pytest.mark.parametrize(
    "func",
    [
        capture,
        up_capture,
        down_capture,
        up_down_capture,
        excess_sharpe,
        batting_average,
        beta_fragility_heuristic,
        alpha_beta,
        up_alpha_beta,
        down_alpha_beta,
    ],
)
def test_mismatched_lengths_raise(func: Callable[..., object]) -> None:
    with pytest.raises(ValueError, match="does not match"):
        func(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2]))


def test_batting_average_empty_and_all_nan() -> None:
    empty = np.array([], dtype=np.float64)
    result = batting_average(empty, empty)
    fields = (result.overall, result.up_market, result.down_market)
    assert all(math.isnan(value) for value in fields)
    all_nan = np.array([_NAN, _NAN])
    result = batting_average(all_nan, all_nan)
    fields = (result.overall, result.up_market, result.down_market)
    assert all(math.isnan(value) for value in fields)


def test_alpha_beta_empty_and_all_nan() -> None:
    empty = np.array([], dtype=np.float64)
    assert all(math.isnan(value) for value in alpha_beta(empty, empty))
    all_nan = np.array([_NAN, _NAN])
    assert all(math.isnan(value) for value in alpha_beta(all_nan, all_nan))


def test_capture_handles_single_observation() -> None:
    assert capture(np.array([0.10]), np.array([0.05]), annualization=2.0) == pytest.approx(
        0.21 / 0.1025
    )


def test_alpha_beta_handles_two_observations() -> None:
    alpha, beta = alpha_beta(np.array([0.02, 0.04]), np.array([0.01, 0.02]))
    assert beta == pytest.approx(2.0)
    assert alpha == pytest.approx(0.0)


def test_tracking_error_hand_computed() -> None:
    """Tracking error is the sample deviation of active returns."""
    returns = np.array([0.02, -0.01, 0.03, 0.01])
    benchmark = np.array([0.01, 0.0, 0.01, 0.02])
    active = returns - benchmark
    expected = float(np.std(active, ddof=1))
    assert tracking_error(returns, benchmark, annualize=False) == pytest.approx(expected)
    assert tracking_error(returns, benchmark, annualization=2.0) == pytest.approx(
        expected * math.sqrt(2.0)
    )
    assert math.isnan(tracking_error([0.01], [0.0]))


def test_active_premium_geometric_and_arithmetic() -> None:
    """Active premium compares period CAGRs on both bases."""
    returns = np.array([0.10, -0.05])
    benchmark = np.array([0.05, 0.0])
    strategy = 1.10 * 0.95 - 1.0
    reference = 1.05 - 1.0
    assert active_premium(returns, benchmark, annualization=2.0) == pytest.approx(
        (1.0 + strategy) / (1.0 + reference) - 1.0
    )
    assert active_premium(
        returns, benchmark, annualization=2.0, basis="arithmetic"
    ) == pytest.approx(strategy - reference)


def test_m_squared_standard_and_excess() -> None:
    """M-squared rescales the return to benchmark volatility."""
    returns = np.array([0.02, -0.01, 0.03, 0.01])
    benchmark = np.array([0.01, 0.0, 0.01, 0.02])
    strategy_return = (np.prod(1.0 + returns) ** (252.0 / returns.size)) - 1.0
    reference_return = (np.prod(1.0 + benchmark) ** (252.0 / benchmark.size)) - 1.0
    strategy_std = np.std(returns, ddof=0) * math.sqrt(252.0)
    reference_std = np.std(benchmark, ddof=0) * math.sqrt(252.0)
    expected = strategy_return * reference_std / strategy_std
    assert m_squared(returns, benchmark) == pytest.approx(expected)
    assert m_squared(returns, benchmark, excess=True) == pytest.approx(
        (1.0 + expected) / (1.0 + reference_return) - 1.0
    )
    assert m_squared(returns, benchmark, excess=True, basis="arithmetic") == pytest.approx(
        expected - reference_return
    )


def test_m_squared_sortino_and_validation() -> None:
    """Sortino M-squared uses downside deviation and validates options."""
    returns = np.array([0.02, -0.01, 0.03, -0.02])
    benchmark = np.array([0.01, -0.02, 0.02, -0.01])
    value = m_squared(returns, benchmark, sortino=True)
    assert np.isfinite(value)
    assert m_squared(returns, benchmark, return_basis="mean") != pytest.approx(
        m_squared(returns, benchmark)
    )
    with pytest.raises(ValueError, match="basis"):
        m_squared(returns, benchmark, basis="bad")
    with pytest.raises(ValueError, match="return_basis"):
        m_squared(returns, benchmark, return_basis="bad")
    assert math.isnan(m_squared([0.01], [0.01]))
    assert math.isnan(m_squared([0.01, 0.01], [0.02, 0.01]))


def test_active_premium_and_m_squared_edge_branches() -> None:
    """Undefined returns and zero denominators yield NaN."""
    assert math.isnan(active_premium([-2.0, 0.5], [0.01, 0.02]))
    assert math.isnan(active_premium([0.01, 0.02], [-1.0, 0.0]))
    assert math.isnan(m_squared([-2.0, 0.5], [0.01, 0.02]))
    assert math.isnan(m_squared([-2.0, 0.5], [0.01, 0.02], sortino=True))
    assert math.isnan(m_squared([0.01, 0.02, 0.03], [0.01, 0.02, 0.03], sortino=True))
    assert math.isnan(m_squared([0.01, 0.02], [-1.0, 0.0], excess=True))
    with pytest.raises(ValueError, match="rf must be finite"):
        m_squared([0.01, 0.02], [0.01, 0.02], rf=float("inf"))
