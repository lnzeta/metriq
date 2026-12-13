"""Surface and DataFrame coverage for the empyrical adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metriq.adapters import empyrical as adapter

pytestmark = pytest.mark.unit


def _series(n_obs: int = 120, seed: int = 51) -> pd.Series:
    """Return a deterministic return series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.01, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Strategy",
    )


def _benchmark(n_obs: int = 120, seed: int = 52) -> pd.Series:
    """Return a deterministic benchmark series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0003, 0.008, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Benchmark",
    )


def test_dataframe_scalar_surface() -> None:
    """Scalar functions map over DataFrame columns where upstream supports it."""
    returns = _series()
    frame = pd.DataFrame({"a": returns, "b": returns * 0.7 + 0.0001})
    for name in (
        "annual_return",
        "cagr",
        "annual_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "downside_risk",
        "calmar_ratio",
        "omega_ratio",
        "tail_ratio",
        "stability_of_timeseries",
        "max_drawdown",
        "value_at_risk",
        "conditional_value_at_risk",
        "cum_returns_final",
        "gpd_risk_estimates",
    ):
        result = getattr(adapter, name)(frame)
        assert isinstance(result, (pd.Series, pd.DataFrame, float, np.ndarray))


def test_aligned_and_variant_functions() -> None:
    """Aligned, up/down, rolling, and fragility variants execute."""
    returns = _series()
    benchmark = _benchmark()
    adapter.alpha_aligned(returns, benchmark)
    adapter.beta_aligned(returns, benchmark)
    adapter.alpha_beta_aligned(returns, benchmark)
    adapter.up_alpha_beta(returns, benchmark)
    adapter.down_alpha_beta(returns, benchmark)
    adapter.beta_fragility_heuristic_aligned(returns, benchmark)
    for name in (
        "roll_alpha",
        "roll_beta",
        "roll_alpha_beta",
        "roll_up_capture",
        "roll_down_capture",
        "roll_up_down_capture",
    ):
        result = getattr(adapter, name)(returns, benchmark, 10)
        assert len(result) == returns.size - 9
    for name in (
        "roll_cagr",
        "roll_max_drawdown",
        "roll_downside_risk",
        "roll_downsize_risk",
    ):
        result = getattr(adapter, name)(returns, 10)
        assert len(result) == returns.size - 9


def test_conversions_and_errors() -> None:
    """Return conversions and documented validation errors execute."""
    returns = _series()
    benchmark = _benchmark()
    prices = pd.Series(
        [100.0, 101.0, 99.0, 103.0],
        index=pd.bdate_range("2020-01-01", periods=4),
    )
    assert len(adapter.simple_returns(prices)) == 3
    assert len(adapter.drawdown_series(_series())) == 120
    with pytest.raises(ValueError, match="unsupported period"):
        adapter.annualization_factor("bad", None)
    with pytest.raises(ValueError, match="convert_to"):
        adapter.aggregate_returns(_series(), "bad")
    with pytest.raises(ValueError, match="same length"):
        adapter.alpha(returns.to_numpy(), benchmark.to_numpy()[:100])


def test_out_buffers_and_edge_arguments() -> None:
    """Out buffers and edge argument branches execute."""
    returns = _series()
    benchmark = _benchmark()
    out = np.empty(())
    adapter.sharpe_ratio(returns, out=out)
    matrix = np.empty((2,))
    adapter.alpha_beta(returns, benchmark, out=matrix)
    assert np.isfinite(adapter.omega_ratio(returns, annualization=1))
    assert np.isnan(adapter.omega_ratio(returns, required_return=-2.0))
    assert np.isnan(adapter.sortino_ratio(returns.iloc[:0]))
    assert np.isnan(adapter.annual_return(returns.iloc[:0]))


def test_batting_and_aggregate_dataframe() -> None:
    """Batting and aggregate functions preserve their containers."""
    returns = _series()
    benchmark = _benchmark()
    result = adapter.batting_average(returns, benchmark)
    assert list(result.index) == ["batting average", "up market", "down market"]
    for frequency in ("weekly", "monthly", "quarterly", "yearly"):
        aggregated = adapter.aggregate_returns(returns, frequency)
        assert isinstance(aggregated, pd.Series)


def test_private_helpers_and_dataframe_rolling() -> None:
    """Private container helpers and DataFrame rolling paths execute."""
    returns = _series()
    benchmark = _benchmark()
    frame = pd.DataFrame({"a": returns, "b": returns * 0.7})
    with pytest.raises(TypeError, match="one series"):
        adapter.stats._values(frame)
    assert isinstance(adapter.stats._map(frame, lambda data: data.mean()), pd.Series)
    assert isinstance(adapter.simple_returns(frame), pd.DataFrame)
    assert isinstance(adapter.cum_returns(frame), pd.DataFrame)
    assert isinstance(adapter.alpha_beta_aligned(frame, frame), np.ndarray)
    with pytest.raises(TypeError, match="one return series"):
        adapter.batting_average(frame, benchmark)
    assert adapter.gpd_risk_estimates(returns.to_numpy()).shape == (5,)
    assert adapter.gpd_risk_estimates_aligned(returns).shape == (5,)
    # Legacy estimator sentinels: short samples and loss-free samples are zeros.
    np.testing.assert_array_equal(adapter.gpd_risk_estimates(np.array([0.01, 0.02])), np.zeros(5))
    np.testing.assert_array_equal(
        adapter.gpd_risk_estimates(np.array([0.01, 0.02, 0.03])), np.zeros(5)
    )
    assert isinstance(adapter.roll_sharpe_ratio(frame, 10), pd.DataFrame)
    assert isinstance(adapter.roll_beta(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_alpha(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_alpha_beta(returns, benchmark, 10), np.ndarray)
    assert isinstance(adapter.roll_up_capture(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_down_capture(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_up_down_capture(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_excess_sharpe(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_alpha_aligned(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_beta_aligned(returns, benchmark, 10), pd.Series)
    assert isinstance(adapter.roll_alpha_beta_aligned(returns, benchmark, 10), np.ndarray)
    assert adapter.annualization_factor("daily", 100) == 100


def test_aggregate_and_numpy_rolling_errors() -> None:
    """Aggregation rejects non-Series input and numpy rolling returns arrays."""
    returns = _series()
    with pytest.raises(TypeError, match="pandas Series"):
        adapter.aggregate_returns(returns.to_numpy(), "weekly")
    undated = pd.Series(returns.to_numpy())
    with pytest.raises(TypeError, match="DatetimeIndex"):
        adapter.aggregate_returns(undated, "weekly")
    result = adapter.roll_sharpe_ratio(returns.to_numpy(), 10)
    assert isinstance(result, np.ndarray)
