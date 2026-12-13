"""Rolling-window metric tests with hand-computed expected values."""

from __future__ import annotations

import sys
from typing import cast

import numpy as np
import pytest

import metriq.optional as optional_pkg
from metriq.core import rolling as rolling_module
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


def test_rolling_capture_excludes_zero_benchmark_periods() -> None:
    """A zero benchmark belongs to neither subset (upstream conditioning)."""
    returns = np.array([0.10, -0.02])
    benchmark = np.array([0.0, -0.01])
    assert np.isnan(rolling_up_capture(returns, benchmark, 2, annualization=2.0)[-1])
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


def _naive_eligible(valid: np.ndarray, *, window: int, policy: str, minimum: int | None) -> bool:
    """Return whether a window segment passes the naive eligibility rules."""
    span = window if minimum is None else minimum
    if valid.size < span:
        return False
    if policy == "propagate":
        return bool(valid.all())
    required = 1 if minimum is None else minimum
    return int(valid.sum()) >= required


def _naive_capture(
    left: np.ndarray,
    right: np.ndarray,
    window: int,
    *,
    sign: int,
    policy: str,
    minimum: int | None,
    annualization: float,
) -> np.ndarray:
    """Reference capture ratios from direct per-window products."""
    result = np.full(left.size, np.nan)
    for index in range(left.size):
        start = max(0, index - window + 1)
        seg_left = left[start : index + 1]
        seg_right = right[start : index + 1]
        valid = ~np.isnan(seg_left) & ~np.isnan(seg_right)
        if not _naive_eligible(valid, window=window, policy=policy, minimum=minimum):
            continue
        if sign > 0:
            mask = valid & (seg_right > 0.0)
        elif sign < 0:
            mask = valid & (seg_right < 0.0)
        else:
            mask = valid
        if not mask.any():
            continue
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            growth_left = np.prod(1.0 + seg_left[mask])
            growth_right = np.prod(1.0 + seg_right[mask])
            exponent = annualization / int(mask.sum())
            result[index] = (growth_left**exponent - 1.0) / (growth_right**exponent - 1.0)
    return result


def _naive_cagr(
    values: np.ndarray,
    window: int,
    *,
    policy: str,
    minimum: int | None,
    annualization: float,
) -> np.ndarray:
    """Reference rolling CAGRs from direct per-window products."""
    result = np.full(values.size, np.nan)
    for index in range(values.size):
        start = max(0, index - window + 1)
        segment = values[start : index + 1]
        valid = ~np.isnan(segment)
        if not _naive_eligible(valid, window=window, policy=policy, minimum=minimum):
            continue
        periods = int(valid.sum()) if policy == "omit" else segment.size
        if periods == 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            result[index] = np.prod(1.0 + segment[valid]) ** (annualization / periods) - 1.0
    return result


def _naive_rolling_max_drawdown(values: np.ndarray, window: int, *, kind: str) -> np.ndarray:
    """Reference rolling max drawdowns over full propagate windows."""
    result = np.full(values.size, np.nan)
    for index in range(window - 1, values.size):
        segment = values[index - window + 1 : index + 1]
        if np.isnan(segment).any():
            continue
        path = np.concatenate(([1.0], np.cumprod(1.0 + segment))) if kind == "returns" else segment
        peaks = np.maximum.accumulate(path)
        result[index] = np.min(path / peaks - 1.0)
    return result


def test_capture_and_cagr_match_direct_products() -> None:
    """Prefix-sum growth matches naive products, sign and zeros included.

    Regression coverage for the O(n) log-prefix rewrite: zero and negative
    growth factors, NaNs, both missing-value policies, and min_periods.
    """
    rng = np.random.default_rng(11)
    for _trial in range(12):
        size = int(rng.integers(6, 30))
        window = int(rng.integers(1, 6))
        left = rng.normal(0.0, 0.3, size)
        right = rng.normal(0.0, 0.3, size)
        left[0] = np.nan
        right[1] = np.nan
        left[2] = -1.5
        right[2] = -1.0
        left[-1] = -1.0
        for policy in ("propagate", "omit"):
            for minimum in (None, 1, window):
                for sign, fn in (
                    (0, rolling_capture),
                    (1, rolling_up_capture),
                    (-1, rolling_down_capture),
                ):
                    _assert_matches(
                        fn(
                            left,
                            right,
                            window,
                            annualization=252.0,
                            nan_policy=policy,
                            min_periods=minimum,
                        ),
                        _naive_capture(
                            left,
                            right,
                            window,
                            sign=sign,
                            policy=policy,
                            minimum=minimum,
                            annualization=252.0,
                        ),
                    )
                _assert_matches(
                    rolling_cagr(
                        left, window, annualization=252.0, nan_policy=policy, min_periods=minimum
                    ),
                    _naive_cagr(left, window, policy=policy, minimum=minimum, annualization=252.0),
                )


def test_rolling_up_capture_excludes_zero_benchmark_periods() -> None:
    """Rolling up-capture conditions on strictly positive benchmark periods."""
    returns = np.array([0.05, 0.02, -0.01, 0.03, 0.01])
    benchmark = np.array([0.0, 0.01, -0.02, 0.005, 0.0])
    _assert_matches(
        rolling_up_capture(returns, benchmark, 5, annualization=252.0),
        _naive_capture(
            returns, benchmark, 5, sign=1, policy="propagate", minimum=None, annualization=252.0
        ),
    )


def test_numba_max_drawdown_dispatch_matches_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threshold-forced numba dispatch matches naive windows, NaNs masked."""
    pytest.importorskip("numba")
    monkeypatch.setattr(rolling_module, "_NUMBA_MIN_WORK", 0)
    monkeypatch.setattr(rolling_module, "_NUMBA_COMPILED_MIN_WORK", 0)
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0, 0.05, 40)
    returns[3] = np.nan
    returns[17] = np.nan
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.05, 40))
    prices[9] = np.nan
    for values, kind in ((returns, "returns"), (prices, "prices")):
        _assert_matches(
            rolling_max_drawdown(values, 5, kind=kind),
            _naive_rolling_max_drawdown(values, 5, kind=kind),
        )
    compiled = rolling_module._numba_compiled_kernels()
    assert "rolling_max_drawdown_returns" in compiled
    assert "rolling_max_drawdown_prices" in compiled


def test_numba_backend_missing_falls_back_to_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unavailable numba disables dispatch even at zero thresholds."""
    monkeypatch.delitem(rolling_module._NUMBA_STATE, "backend", raising=False)
    monkeypatch.delattr(optional_pkg, "numba", raising=False)
    monkeypatch.setitem(sys.modules, "metriq.optional.numba", None)
    monkeypatch.setattr(rolling_module, "_NUMBA_MIN_WORK", 0)
    monkeypatch.setattr(rolling_module, "_NUMBA_COMPILED_MIN_WORK", 0)
    assert rolling_module._numba_backend() is None
    returns = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    _assert_matches(
        rolling_max_drawdown(returns, 3),
        _naive_rolling_max_drawdown(returns, 3, kind="returns"),
    )


def test_capture_family_empty_inputs() -> None:
    """Empty samples yield empty capture/CAGR results (no kernel path)."""
    empty = np.empty(0)
    assert rolling_capture(empty, empty, 5).size == 0
    assert rolling_up_capture(empty, empty, 5).size == 0
    assert rolling_down_capture(empty, empty, 5).size == 0
    assert rolling_up_down_capture(empty, empty, 5).size == 0
    assert rolling_cagr(empty, 5).size == 0
    growth = rolling_module._window_growth(
        empty, np.empty(0, dtype=bool), np.empty(0, dtype=np.int64)
    )
    assert growth.size == 0
