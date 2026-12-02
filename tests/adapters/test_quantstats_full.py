"""Broad parity tests for the full quantstats 0.0.86 stats surface."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import quantstats as upstream

from metriq.adapters import quantstats as adapter

pytestmark = [pytest.mark.golden, pytest.mark.filterwarnings("ignore::RuntimeWarning")]


def _returns(n_obs: int = 400, seed: int = 41) -> pd.Series:
    """Return a deterministic return series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.011, n_obs),
        index=pd.bdate_range("2019-01-02", periods=n_obs),
        name="Strategy",
    )


def _benchmark(n_obs: int = 400, seed: int = 42) -> pd.Series:
    """Return a deterministic benchmark series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0003, 0.008, n_obs),
        index=pd.bdate_range("2019-01-02", periods=n_obs),
        name="Benchmark",
    )


def _assert_frame_equal(left: pd.DataFrame, right: pd.DataFrame) -> None:
    """Compare a frame's labels, numeric columns, and string columns."""
    assert list(left.columns) == list(right.columns)
    assert list(left.index) == list(right.index)
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(left[column]):
            np.testing.assert_allclose(
                left[column].to_numpy(dtype=float),
                right[column].to_numpy(dtype=float),
                rtol=1e-7,
                atol=1e-9,
                equal_nan=True,
            )
        else:
            assert list(left[column]) == list(right[column])


def _assert_series_equal(left: pd.Series, right: pd.Series) -> None:
    """Compare a series' labels and numeric values."""
    assert list(left.index) == list(right.index)
    np.testing.assert_allclose(
        left.to_numpy(dtype=float),
        right.to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-9,
        equal_nan=True,
    )


def _assert_dict_equal(left: dict[str, Any], right: dict[str, Any]) -> None:
    """Compare a dictionary's keys and scalar or list values."""
    assert set(left) == set(right)
    for key, first in left.items():
        second = right[key]
        if isinstance(first, dict):
            assert set(first) == set(second)
        elif isinstance(first, list):
            np.testing.assert_allclose(first, second, equal_nan=True)
        else:
            assert float(first) == pytest.approx(float(second), rel=1e-7, abs=1e-9)


def _assert_equal(left: Any, right: Any) -> None:
    """Compare the container shapes and numeric values used by the adapter."""
    if isinstance(left, pd.DataFrame):
        assert isinstance(right, pd.DataFrame)
        _assert_frame_equal(left, right)
    elif isinstance(left, pd.Series):
        assert isinstance(right, pd.Series)
        _assert_series_equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict)
        _assert_dict_equal(left, right)
    else:
        assert float(left) == pytest.approx(float(right), rel=1e-7, abs=1e-9)


UNARY = (
    "pct_rank",
    "compsum",
    "comp",
    "distribution",
    "expected_return",
    "geometric_mean",
    "ghpr",
    "outliers",
    "remove_outliers",
    "best",
    "worst",
    "consecutive_wins",
    "consecutive_losses",
    "exposure",
    "win_rate",
    "avg_return",
    "avg_win",
    "avg_loss",
    "volatility",
    "rolling_volatility",
    "implied_volatility",
    "autocorr_penalty",
    "sharpe",
    "smart_sharpe",
    "rolling_sharpe",
    "sortino",
    "smart_sortino",
    "rolling_sortino",
    "adjusted_sortino",
    "probabilistic_sharpe_ratio",
    "probabilistic_sortino_ratio",
    "probabilistic_adjusted_sortino_ratio",
    "omega",
    "gain_to_pain_ratio",
    "cagr",
    "rar",
    "skew",
    "kurtosis",
    "calmar",
    "ulcer_index",
    "ulcer_performance_index",
    "upi",
    "serenity_index",
    "risk_of_ruin",
    "ror",
    "value_at_risk",
    "var",
    "conditional_value_at_risk",
    "cvar",
    "expected_shortfall",
    "tail_ratio",
    "payoff_ratio",
    "win_loss_ratio",
    "profit_ratio",
    "profit_factor",
    "cpc_index",
    "common_sense_ratio",
    "outlier_win_ratio",
    "outlier_loss_ratio",
    "recovery_factor",
    "risk_return_ratio",
    "max_drawdown",
    "to_drawdown_series",
    "kelly_criterion",
    "monthly_returns",
    "drawdown_details",
)

PAIRED = (
    "treynor_ratio",
    "r_squared",
    "r2",
    "information_ratio",
    "greeks",
    "rolling_greeks",
    "compare",
)


@pytest.mark.parametrize("name", UNARY)
def test_unary_stats_parity(name: str) -> None:
    """Every unary statistics function matches the pinned upstream."""
    returns = _returns()
    _assert_equal(getattr(upstream.stats, name)(returns), getattr(adapter.stats, name)(returns))


@pytest.mark.parametrize("name", PAIRED)
def test_paired_stats_parity(name: str) -> None:
    """Every benchmark-relative statistics function matches the pinned upstream."""
    returns = _returns()
    benchmark = _benchmark()
    _assert_equal(
        getattr(upstream.stats, name)(returns, benchmark),
        getattr(adapter.stats, name)(returns, benchmark),
    )


def test_weekly_aggregation_matches_upstream() -> None:
    """Weekly aliases aggregate by ISO week instead of falling back to month."""
    returns = _returns(120)
    for name in ("expected_return", "best", "worst", "win_rate"):
        expected = getattr(upstream.stats, name)(returns, aggregate="W")
        actual = getattr(adapter.stats, name)(returns, aggregate="W")
        assert actual == pytest.approx(expected, rel=1e-7, abs=1e-9), name
    assert adapter.stats.gain_to_pain_ratio(returns, resolution="W") == pytest.approx(
        upstream.stats.gain_to_pain_ratio(returns, resolution="W"),
        rel=1e-7,
        abs=1e-9,
    )


@pytest.mark.parametrize(
    "name",
    ["montecarlo_sharpe", "montecarlo_drawdown", "montecarlo_cagr"],
)
def test_montecarlo_distribution_parity(name: str) -> None:
    """Monte Carlo summary dictionaries match the pinned upstream."""
    returns = _returns()
    _assert_equal(
        getattr(upstream.stats, name)(returns, sims=25, seed=7),
        getattr(adapter.stats, name)(returns, sims=25, seed=7),
    )


def test_montecarlo_container_parity() -> None:
    """The Monte Carlo result container exposes matching numeric payloads."""
    returns = _returns()
    expected = upstream.stats.montecarlo(returns, sims=25, seed=7)
    actual = adapter.stats.montecarlo(returns, sims=25, seed=7)
    np.testing.assert_allclose(
        expected.data.to_numpy(dtype=float),
        actual.data.to_numpy(dtype=float),
        equal_nan=True,
    )
    _assert_equal(expected.stats, actual.stats)
    _assert_equal(expected.maxdd, actual.maxdd)
    assert expected.bust_probability == actual.bust_probability
    assert expected.goal_probability == actual.goal_probability
    with pytest.raises(NotImplementedError):
        actual.plot()


def test_public_surface_has_every_upstream_name() -> None:
    """Every public upstream stats name exists on the adapter namespace."""
    expected = {name for name in dir(upstream.stats) if not name.startswith("_")}
    expected -= {
        "pd",
        "np",
        "warn",
        "stats",
        "utils",
        "safe_concat",
        "safe_resample",
        "validate_input",
    }
    missing = sorted(name for name in expected if not hasattr(adapter.stats, name))
    assert not missing
