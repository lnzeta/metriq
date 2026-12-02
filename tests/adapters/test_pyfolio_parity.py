"""Parity and boundary tests for the pyfolio 0.10.2 adapter."""

from __future__ import annotations

import subprocess
import sys
from typing import cast

import numpy as np
import pandas as pd
import pyfolio
import pytest

from metriq.adapters import pyfolio as adapter

pytestmark = [pytest.mark.golden, pytest.mark.filterwarnings("ignore::DeprecationWarning")]


def _series(n_obs: int = 260, seed: int = 31) -> pd.Series:
    """Return a deterministic return series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.01, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Strategy",
    )


def _benchmark(n_obs: int = 260, seed: int = 32) -> pd.Series:
    """Return a deterministic benchmark series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0003, 0.008, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Benchmark",
    )


def _assert_close(left: object, right: object) -> None:
    """Compare scalars, Series, or DataFrames with NaN tolerance."""
    if isinstance(left, pd.DataFrame):
        assert isinstance(right, pd.DataFrame)
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-8, atol=1e-10)
    elif isinstance(left, pd.Series):
        assert isinstance(right, pd.Series)
        pd.testing.assert_series_equal(left, right, check_exact=False, rtol=1e-8, atol=1e-10)
    elif isinstance(left, np.ndarray):
        np.testing.assert_allclose(
            np.asarray(left, dtype=float),
            np.asarray(cast("np.ndarray", right), dtype=float),
            rtol=1e-8,
            atol=1e-10,
            equal_nan=True,
        )
    else:
        assert float(cast("float", left)) == pytest.approx(
            float(cast("float", right)), rel=1e-8, abs=1e-10
        )


SCALARS = (
    "annual_return",
    "annual_volatility",
    "calmar_ratio",
    "omega_ratio",
    "sortino_ratio",
    "downside_risk",
    "sharpe_ratio",
    "stability_of_timeseries",
    "tail_ratio",
    "max_drawdown",
    "value_at_risk",
    "common_sense_ratio",
)


@pytest.mark.parametrize("name", SCALARS)
def test_scalar_parity(name: str) -> None:
    """Returns-level scalar functions match the pinned upstream."""
    returns = _series()
    _assert_close(getattr(pyfolio.timeseries, name)(returns), getattr(adapter, name)(returns))


def test_factor_and_rolling_parity() -> None:
    """Factor and rolling functions match the pinned upstream."""
    returns = _series()
    benchmark = _benchmark()
    _assert_close(
        pyfolio.timeseries.alpha_beta(returns, benchmark),
        adapter.alpha_beta(returns, benchmark),
    )
    _assert_close(
        pyfolio.timeseries.rolling_beta(returns, benchmark, 20),
        adapter.rolling_beta(returns, benchmark, 20),
    )
    _assert_close(
        pyfolio.timeseries.rolling_sharpe(returns, 20),
        adapter.rolling_sharpe(returns, 20),
    )
    _assert_close(
        pyfolio.timeseries.rolling_volatility(returns, 20),
        adapter.rolling_volatility(returns, 20),
    )


def test_perf_stats_parity() -> None:
    """The performance-statistics Series matches upstream row order and values."""
    returns = _series()
    benchmark = _benchmark()
    expected = pyfolio.timeseries.perf_stats(returns)
    actual = adapter.perf_stats(returns)
    assert list(expected.index) == list(actual.index)
    np.testing.assert_allclose(
        expected.to_numpy(dtype=float),
        actual.to_numpy(dtype=float),
        rtol=1e-8,
        atol=1e-10,
        equal_nan=True,
    )
    with_benchmark = adapter.perf_stats(returns, factor_returns=benchmark)
    assert list(with_benchmark.index)[-2:] == ["Alpha", "Beta"]


def test_drawdown_table_and_interesting_ranges() -> None:
    """Drawdown tables and event slicing match the pinned upstream."""
    returns = _series()
    _assert_close(
        pyfolio.timeseries.gen_drawdown_table(returns, top=3),
        adapter.gen_drawdown_table(returns, top=3),
    )
    expected = pyfolio.timeseries.extract_interesting_date_ranges(returns)
    actual = adapter.extract_interesting_date_ranges(returns)
    assert list(expected) == list(actual)


def test_positions_and_gross_lev_raise() -> None:
    """Position-level surfaces raise."""
    returns = _series()
    positions = pd.DataFrame({"cash": np.ones(returns.size)}, index=returns.index)
    with pytest.raises(NotImplementedError):
        adapter.gross_lev(positions)
    with pytest.raises(NotImplementedError):
        adapter.perf_stats(returns, positions=positions)


def test_import_boundary_does_not_load_upstream() -> None:
    """Importing the adapter never imports upstream pyfolio or scipy."""
    code = (
        "import sys; import metriq.adapters.pyfolio; "
        "assert 'pyfolio' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
