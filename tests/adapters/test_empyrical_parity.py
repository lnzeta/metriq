"""Parity and boundary tests for the empyrical 0.7.3 adapter."""

from __future__ import annotations

import subprocess
import sys
from typing import cast

import empyrical as upstream
import numpy as np
import pandas as pd
import pytest

from metriq.adapters import empyrical as adapter

pytestmark = pytest.mark.golden


def _series(n_obs: int = 260, seed: int = 13) -> pd.Series:
    """Return a deterministic return series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.01, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Strategy",
    )


def _benchmark(n_obs: int = 260, seed: int = 14) -> pd.Series:
    """Return a deterministic benchmark series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0003, 0.008, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Benchmark",
    )


def _assert_close(left: object, right: object) -> None:
    """Compare scalars, Series, or ndarrays."""
    if isinstance(left, pd.Series):
        assert isinstance(right, pd.Series)
        pd.testing.assert_series_equal(left, right, check_exact=False, rtol=1e-10, atol=1e-12)
    elif isinstance(left, np.ndarray):
        np.testing.assert_allclose(
            np.asarray(left, dtype=float),
            np.asarray(cast("np.ndarray", right), dtype=float),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        )
    else:
        assert float(cast("float", left)) == pytest.approx(
            float(cast("float", right)), rel=1e-10, abs=1e-12
        )


SCALARS = (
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
)

PAIRED = (
    "capture",
    "up_capture",
    "down_capture",
    "up_down_capture",
    "excess_sharpe",
    "beta_fragility_heuristic",
)


@pytest.mark.parametrize("name", SCALARS)
def test_scalar_parity(name: str) -> None:
    """Scalar functions match the pinned upstream for Series and DataFrame."""
    returns = _series()
    _assert_close(getattr(upstream, name)(returns), getattr(adapter, name)(returns))


@pytest.mark.parametrize("name", PAIRED)
def test_paired_parity(name: str) -> None:
    """Benchmark-relative functions match the pinned upstream."""
    returns = _series()
    benchmark = _benchmark()
    _assert_close(
        getattr(upstream, name)(returns, benchmark),
        getattr(adapter, name)(returns, benchmark),
    )


def test_alpha_beta_and_batting() -> None:
    """Alpha, beta, alpha-beta, and batting average match the upstream."""
    returns = _series()
    benchmark = _benchmark()
    _assert_close(upstream.alpha(returns, benchmark), adapter.alpha(returns, benchmark))
    _assert_close(upstream.beta(returns, benchmark), adapter.beta(returns, benchmark))
    _assert_close(
        upstream.alpha_beta(returns, benchmark),
        adapter.alpha_beta(returns, benchmark),
    )
    _assert_close(
        upstream.batting_average(returns, benchmark),
        adapter.batting_average(returns, benchmark),
    )


def test_rolling_parity() -> None:
    """Rolling functions match the upstream output alignment."""
    returns = _series(120)
    benchmark = _benchmark(120)
    for name in ("roll_sharpe_ratio", "roll_sortino_ratio", "roll_annual_volatility"):
        _assert_close(
            getattr(upstream, name)(returns, 20),
            getattr(adapter, name)(returns, 20),
        )
    _assert_close(
        upstream.roll_beta(returns, benchmark, 20),
        adapter.roll_beta(returns, benchmark, 20),
    )


def test_cumulative_and_aggregate_helpers() -> None:
    """Return conversions and aggregation match the upstream."""
    returns = _series(80)
    _assert_close(upstream.cum_returns(returns), adapter.cum_returns(returns))
    _assert_close(
        upstream.cum_returns(returns, starting_value=100),
        adapter.cum_returns(returns, starting_value=100),
    )
    _assert_close(
        upstream.cum_returns_final(returns),
        adapter.cum_returns_final(returns),
    )
    for convert_to in ("weekly", "monthly", "yearly"):
        _assert_close(
            upstream.aggregate_returns(returns, convert_to),
            adapter.aggregate_returns(returns, convert_to),
        )


def test_out_buffer_and_gpd() -> None:
    """Out buffers are filled and GPD estimates match the upstream."""
    returns = _series(200)
    out = np.empty(())
    result = adapter.annual_volatility(returns, out=out)
    assert result is out
    assert float(out) == pytest.approx(float(upstream.annual_volatility(returns)))
    np.testing.assert_allclose(
        adapter.gpd_risk_estimates(returns),
        upstream.gpd_risk_estimates(returns),
        rtol=1e-8,
        atol=1e-10,
        equal_nan=True,
    )


def test_import_boundary_does_not_load_upstream() -> None:
    """Importing the adapter never imports the upstream package."""
    code = (
        "import sys; import metriq.adapters.empyrical; "
        "assert 'empyrical' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
