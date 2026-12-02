"""Rolling-window metric tests with hand-computed expected values."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from metriq.core.rolling import (
    rolling_alpha,
    rolling_alpha_beta,
    rolling_beta,
    rolling_cagr,
    rolling_capture,
    rolling_correlation,
    rolling_down_capture,
    rolling_downside_risk,
    rolling_excess_sharpe,
    rolling_max_drawdown,
    rolling_sharpe,
    rolling_sortino,
    rolling_up_capture,
    rolling_up_down_capture,
    rolling_volatility,
)

pytestmark = pytest.mark.unit


def _assert_matches(result: np.ndarray, expected: np.ndarray) -> None:
    """Compare two float arrays including NaN positions."""
    assert result.dtype == np.float64
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected)


def test_rolling_volatility_known_values() -> None:
    """Two-observation sample deviations are constant for evenly spaced returns."""
    returns = np.array([0.01, 0.02, 0.03, 0.04])
    expected = np.array([np.nan, 0.01 / np.sqrt(2), 0.01 / np.sqrt(2), 0.01 / np.sqrt(2)])
    _assert_matches(rolling_volatility(returns, 2, annualize=False), expected)
    _assert_matches(
        rolling_volatility(returns, 2, annualization=4.0),
        expected * 2.0,
    )
    three = np.array([np.nan, np.nan, 0.01, 0.01])
    _assert_matches(rolling_volatility(returns, 3, annualize=False), three)


def test_rolling_volatility_ddof_and_constant_series() -> None:
    """Zero dispersion is reported as zero volatility, not NaN."""
    returns = np.array([0.01, 0.02, 0.03])
    expected = np.array([np.nan, 0.005, 0.005])
    _assert_matches(rolling_volatility(returns, 2, annualize=False, ddof=0), expected)
    constant = np.full(4, 0.02)
    _assert_matches(rolling_volatility(constant, 2), np.array([np.nan, 0.0, 0.0, 0.0]))


def test_rolling_sharpe_known_values() -> None:
    """Sharpe divides the window mean by its sample deviation."""
    returns = np.array([0.01, 0.02, 0.03, 0.04])
    expected = np.array([np.nan, 2.121320343559643, 3.5355339059327378, 4.949747468305833])
    _assert_matches(rolling_sharpe(returns, 2, annualize=False), expected)
    _assert_matches(
        rolling_sharpe(returns, 2, annualization=4.0),
        expected * 2.0,
    )
    _assert_matches(rolling_sharpe(np.full(4, 0.02), 2), np.full(4, np.nan))


def test_rolling_sortino_and_downside_risk() -> None:
    """Sortino uses the root-mean-square shortfall as its denominator."""
    returns = np.array([0.02, -0.01, 0.03, -0.02])
    means = np.array([np.nan, 0.005, 0.01, 0.005])
    deviations = np.array([np.nan, np.sqrt(0.0001 / 2), np.sqrt(0.0001 / 2), np.sqrt(0.0004 / 2)])
    _assert_matches(rolling_sortino(returns, 2, annualize=False), means / deviations)
    _assert_matches(rolling_downside_risk(returns, 2, annualize=False), deviations)
    _assert_matches(
        rolling_downside_risk(returns, 2, annualization=4.0),
        deviations * 2.0,
    )
    _assert_matches(rolling_sortino(np.full(4, 0.02), 2), np.full(4, np.nan))


def test_rolling_beta_and_alpha_known_values() -> None:
    """An affine relation gives beta two and a constant geometric alpha."""
    benchmark = np.array([0.01, 0.03, 0.00, 0.02])
    returns = 2.0 * benchmark + 0.001
    expected_beta = np.array([np.nan, 2.0, 2.0, 2.0])
    expected_alpha = np.array([np.nan, 1.001**2 - 1.0, 1.001**2 - 1.0, 1.001**2 - 1.0])
    _assert_matches(rolling_beta(returns, benchmark, 2, ddof=0), expected_beta)
    _assert_matches(rolling_beta(returns, benchmark, 2), expected_beta)
    _assert_matches(
        rolling_alpha(returns, benchmark, 2, annualization=2.0),
        expected_alpha,
    )
    alpha, beta = rolling_alpha_beta(returns, benchmark, 2, annualization=2.0, ddof=0)
    _assert_matches(alpha, expected_alpha)
    _assert_matches(beta, expected_beta)
    _assert_matches(
        rolling_alpha(
            returns,
            benchmark,
            2,
            annualization=2.0,
            alpha_basis="arithmetic",
        ),
        np.array([np.nan, 0.002, 0.002, 0.002]),
    )


def test_rolling_correlation_known_values() -> None:
    """Correlation is one or minus one for exact linear relations."""
    benchmark = np.array([0.01, 0.03, -0.01, 0.02])
    _assert_matches(
        rolling_correlation(3.0 * benchmark, benchmark, 3),
        np.array([np.nan, np.nan, 1.0, 1.0]),
    )
    _assert_matches(
        rolling_correlation(-2.0 * benchmark, benchmark, 3),
        np.array([np.nan, np.nan, -1.0, -1.0]),
    )
    _assert_matches(
        rolling_correlation(np.zeros(4), benchmark, 3),
        np.full(4, np.nan),
    )


def test_rolling_capture_known_values() -> None:
    """Capture annualizes both legs before dividing."""
    returns = np.array([0.10, 0.10, -0.02])
    benchmark = np.array([0.05, 0.05, -0.01])
    expected = np.array([np.nan, 0.21 / 0.1025, (1.10 * 0.98 - 1.0) / (1.05 * 0.99 - 1.0)])
    _assert_matches(rolling_capture(returns, benchmark, 2, annualization=2.0), expected)
    _assert_matches(
        rolling_up_capture(returns, benchmark, 2, annualization=2.0),
        np.array([np.nan, 0.21 / 0.1025, 0.21 / 0.1025]),
    )
    down = (-0.0396) / (-0.0199)
    _assert_matches(
        rolling_down_capture(returns, benchmark, 2, annualization=2.0),
        np.array([np.nan, np.nan, down]),
    )
    _assert_matches(
        rolling_up_down_capture(returns, benchmark, 2, annualization=2.0),
        np.array([np.nan, np.nan, (0.21 / 0.1025) / down]),
    )


def test_rolling_capture_treats_zero_benchmark_as_up() -> None:
    """A zero benchmark belongs to the up-market subset."""
    returns = np.array([0.10, -0.02])
    benchmark = np.array([0.0, -0.01])
    assert np.isinf(rolling_up_capture(returns, benchmark, 2, annualization=2.0)[-1])
    expected_down = (-0.0396) / (-0.0199)
    assert rolling_down_capture(returns, benchmark, 2, annualization=2.0)[-1] == pytest.approx(
        expected_down
    )


def test_rolling_max_drawdown_returns_and_prices() -> None:
    """Returns compound from a unit anchor; prices use their in-window peak."""
    returns = np.array([0.10, -0.20, 0.05])
    _assert_matches(
        rolling_max_drawdown(returns, 2),
        np.array([np.nan, -0.20, -0.20]),
    )
    prices = np.array([100.0, 120.0, 90.0, 110.0])
    _assert_matches(
        rolling_max_drawdown(prices, 2, kind="prices"),
        np.array([np.nan, 0.0, -0.25, 0.0]),
    )
    _assert_matches(
        rolling_max_drawdown(prices, 3, kind="prices"),
        np.array([np.nan, np.nan, -0.25, -0.25]),
    )


def test_rolling_cagr_known_values() -> None:
    """CAGR compounds each window and annualizes by its observed period count."""
    returns = np.array([0.10, 0.10, -0.05])
    _assert_matches(
        rolling_cagr(returns, 2, annualization=2.0),
        np.array([np.nan, 0.21, 0.045]),
    )
    _assert_matches(
        rolling_cagr(returns, 1, annualization=1.0),
        returns,
    )


def test_rolling_excess_sharpe_known_values() -> None:
    """Excess Sharpe is per-period active mean over active deviation."""
    returns = np.array([0.02, 0.00, 0.03])
    benchmark = np.array([0.01, 0.01, 0.01])
    active = returns - benchmark
    expected = np.array([np.nan, np.nan, active.mean() / active.std(ddof=1)])
    _assert_matches(rolling_excess_sharpe(returns, benchmark, 3), expected)
    _assert_matches(
        rolling_excess_sharpe(np.full(3, 0.02), np.full(3, 0.01), 3),
        np.full(3, np.nan),
    )


def test_rolling_nan_policy_propagate_and_omit() -> None:
    """Omit drops missing values while propagate rejects the whole window."""
    returns = np.array([0.01, np.nan, 0.03, 0.02, 0.04])
    propagated = rolling_volatility(returns, 3, annualize=False, min_periods=2)
    _assert_matches(propagated, np.array([np.nan, np.nan, np.nan, np.nan, 0.01]))
    omitted = rolling_volatility(
        returns,
        3,
        annualize=False,
        nan_policy="omit",
        min_periods=2,
    )
    _assert_matches(
        omitted,
        np.array(
            [
                np.nan,
                np.nan,
                np.std([0.01, 0.03], ddof=1),
                np.std([0.03, 0.02], ddof=1),
                0.01,
            ]
        ),
    )


def test_rolling_omit_compounds_and_draws_down_without_missing_factors() -> None:
    """Omit treats missing returns as zero growth rather than a total loss."""
    returns = np.array([0.10, np.nan, -0.20])
    _assert_matches(
        rolling_cagr(
            returns,
            2,
            annualization=2.0,
            nan_policy="omit",
            min_periods=1,
        ),
        np.array([0.21, 0.21, -0.36]),
    )
    _assert_matches(
        rolling_max_drawdown(
            returns,
            2,
            nan_policy="omit",
            min_periods=1,
        ),
        np.array([0.0, 0.0, -0.20]),
    )


def test_rolling_omit_defaults_to_full_span() -> None:
    """Omit keeps the full time window but computes from remaining observations."""
    returns = np.array([0.10, np.nan, 0.20])
    _assert_matches(
        rolling_cagr(returns, 2, annualization=2.0, nan_policy="omit"),
        np.array([np.nan, 0.21, 0.44]),
    )
    _assert_matches(
        rolling_cagr(returns, 2, annualization=2.0),
        np.full(3, np.nan),
    )


def test_rolling_leading_nans_and_min_periods() -> None:
    """Leading NaNs propagate until enough observations are retained."""
    returns = np.array([np.nan, 0.01, 0.02, 0.04])
    propagated = rolling_volatility(returns, 2, annualize=False, min_periods=1)
    _assert_matches(
        propagated,
        np.array([np.nan, np.nan, 0.01 / np.sqrt(2), 0.02 / np.sqrt(2)]),
    )
    omitted = rolling_volatility(
        returns,
        2,
        annualize=False,
        ddof=0,
        nan_policy="omit",
        min_periods=1,
    )
    _assert_matches(
        omitted,
        np.array([np.nan, 0.0, 0.005, 0.01]),
    )
    partial = rolling_volatility(np.array([0.01, 0.02, 0.03]), 3, annualize=False, min_periods=2)
    _assert_matches(
        partial,
        np.array([np.nan, np.std([0.01, 0.02], ddof=1), 0.01]),
    )


def test_rolling_window_one() -> None:
    """A one-observation window is only defined for non-dispersion statistics."""
    returns = np.array([0.10, -0.10])
    benchmark = np.array([0.05, -0.05])
    _assert_matches(
        rolling_cagr(returns, 1, annualization=1.0),
        returns,
    )
    _assert_matches(
        rolling_capture(returns, benchmark, 1, annualization=1.0),
        np.array([2.0, 2.0]),
    )
    _assert_matches(
        rolling_max_drawdown(returns, 1),
        np.array([0.0, -0.10]),
    )
    _assert_matches(rolling_volatility(returns, 1), np.full(2, np.nan))
    _assert_matches(rolling_sharpe(returns, 1), np.full(2, np.nan))
    _assert_matches(rolling_beta(returns, benchmark, 1), np.full(2, np.nan))
    _assert_matches(rolling_correlation(returns, benchmark, 1), np.full(2, np.nan))


def test_rolling_window_larger_than_input() -> None:
    """A default window longer than the sample yields all NaN."""
    returns = np.array([0.01, 0.02, 0.03])
    benchmark = np.array([0.00, 0.01, 0.02])
    nan_result = np.full(3, np.nan)
    for result in (
        rolling_volatility(returns, 5),
        rolling_sharpe(returns, 5),
        rolling_sortino(returns, 5),
        rolling_downside_risk(returns, 5),
        rolling_cagr(returns, 5),
        rolling_max_drawdown(returns, 5),
        rolling_excess_sharpe(returns, benchmark, 5),
        rolling_beta(returns, benchmark, 5),
        rolling_alpha(returns, benchmark, 5),
        rolling_correlation(returns, benchmark, 5),
        rolling_capture(returns, benchmark, 5),
        rolling_up_capture(returns, benchmark, 5),
        rolling_down_capture(returns, benchmark, 5),
        rolling_up_down_capture(returns, benchmark, 5),
    ):
        _assert_matches(result, nan_result)
    alpha, beta = rolling_alpha_beta(returns, benchmark, 5)
    _assert_matches(alpha, nan_result)
    _assert_matches(beta, nan_result)


def test_rolling_empty_input() -> None:
    """Every rolling function returns an empty float64 array for empty input."""
    empty = np.array([], dtype=np.float64)
    for result in (
        rolling_volatility(empty, 2),
        rolling_sharpe(empty, 2),
        rolling_sortino(empty, 2),
        rolling_downside_risk(empty, 2),
        rolling_cagr(empty, 2),
        rolling_max_drawdown(empty, 2),
        rolling_correlation(empty, empty, 2),
        rolling_capture(empty, empty, 2),
    ):
        assert result.dtype == np.float64
        assert result.size == 0


def test_rolling_alpha_and_beta_undefined_cases() -> None:
    """Constant benchmarks leave beta and alpha undefined."""
    returns = np.array([0.01, 0.02, 0.03, 0.04])
    benchmark = np.full(4, 0.01)
    _assert_matches(rolling_beta(returns, benchmark, 2), np.full(4, np.nan))
    _assert_matches(rolling_alpha(returns, benchmark, 2), np.full(4, np.nan))
    _assert_matches(
        rolling_alpha(returns, benchmark, 1),
        np.full(4, np.nan),
    )


def test_rolling_validation_errors() -> None:
    """Invalid windows, policies, and inputs raise rather than silently filling."""
    returns = np.array([0.01, 0.02, 0.03])
    benchmark = np.array([0.00, 0.01, 0.02])
    with pytest.raises(ValueError, match="window must be positive"):
        rolling_volatility(returns, 0)
    with pytest.raises(TypeError, match="window must be an integer"):
        rolling_volatility(returns, cast("int", 1.5))
    with pytest.raises(ValueError, match="min_periods"):
        rolling_volatility(returns, 2, min_periods=0)
    with pytest.raises(ValueError, match="min_periods"):
        rolling_volatility(returns, 2, min_periods=3)
    with pytest.raises(ValueError, match="nan_policy"):
        rolling_volatility(returns, 2, nan_policy="skip")
    with pytest.raises(ValueError, match="annualization"):
        rolling_sharpe(returns, 2, annualization=0.0)
    with pytest.raises(ValueError, match="annualization"):
        rolling_cagr(returns, 2, annualization=-1.0)
    with pytest.raises(ValueError, match="ddof"):
        rolling_beta(returns, benchmark, 2, ddof=-1)
    with pytest.raises(ValueError, match="alpha_basis"):
        rolling_alpha(returns, benchmark, 2, alpha_basis="other")
    with pytest.raises(ValueError, match="kind"):
        rolling_max_drawdown(returns, 2, kind="other")
    with pytest.raises(ValueError, match="does not match"):
        rolling_beta(returns, benchmark[:2], 2)
    with pytest.raises(ValueError, match="does not match"):
        rolling_capture(returns, benchmark[:2], 2)
    with pytest.raises(ValueError, match="does not match"):
        rolling_excess_sharpe(returns, benchmark[:2], 2)
    with pytest.raises(ValueError, match="required_return"):
        rolling_downside_risk(returns, 2, required_return=float("nan"))


def test_numba_dispatch_for_large_workloads() -> None:
    """Large finite rolling workloads use the optional numba backend."""
    pytest.importorskip("numba")
    rng = np.random.default_rng(20240101)
    size = 200_010
    window = 252
    returns = rng.normal(0.0004, 0.009, size)
    benchmark = rng.normal(0.0002, 0.008, size)
    cases = (
        rolling_max_drawdown(returns, window),
        rolling_capture(returns, benchmark, window),
        rolling_cagr(returns, window),
    )
    for values in cases:
        assert values.shape == returns.shape
        assert np.isfinite(values[window - 1 :]).all()
