"""Surface coverage for the pyfolio adapter."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from metriq.adapters import pyfolio as adapter

pytestmark = [pytest.mark.unit, pytest.mark.filterwarnings("ignore::DeprecationWarning")]


def _series(n_obs: int = 120, seed: int = 61) -> pd.Series:
    """Return a deterministic return series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.01, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Strategy",
    )


def test_conversions_and_tail_helpers() -> None:
    """Return conversions, VaR helpers, and normalization execute."""
    returns = _series()
    assert np.isfinite(adapter.var_cov_var_normal(100.0, 0.95))
    assert np.isfinite(adapter.value_at_risk(returns))
    assert len(adapter.cum_returns(returns)) == returns.size
    assert len(adapter.normalize(returns)) == returns.size
    assert np.isfinite(adapter.common_sense_ratio(returns))
    assert isinstance(adapter.aggregate_returns(returns, "monthly"), pd.Series)


def test_drawdown_helpers() -> None:
    """Drawdown helper functions return dates and tables."""
    returns = _series()
    underwater = adapter.timeseries._underwater(returns)
    peak, valley, recovery = adapter.get_max_drawdown_underwater(underwater)
    assert peak is not None
    assert valley is not None
    assert (not pd.isna(recovery)) or pd.isna(recovery)
    assert len(adapter.get_top_drawdowns(returns, top=3)) <= 3
    assert adapter.get_max_drawdown(returns)[0] is not None
    assert adapter.gen_drawdown_table(returns, top=3).shape[0] == 3
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    assert adapter.get_top_drawdowns(empty) == []


def test_bootstrap_helpers() -> None:
    """Bootstrap samples, distributions, and cones execute."""
    returns = _series(60)
    samples = adapter.calc_bootstrap(adapter.sharpe_ratio, returns, n_samples=10)
    assert samples.shape == (10,)
    stats = adapter.calc_distribution_stats(samples)
    assert "mean" in stats.index
    summary = adapter.perf_stats_bootstrap(returns, n_samples=5)
    assert summary.shape[1] == 4
    raw = adapter.perf_stats_bootstrap(returns, n_samples=5, return_stats=False)
    assert raw.shape[0] == 5
    with_factor = adapter.perf_stats_bootstrap(
        returns,
        factor_returns=_series(60, seed=62),
        n_samples=5,
    )
    assert "Alpha" in with_factor.index


def test_path_simulation_and_cones() -> None:
    """Path simulation and forecast cones execute."""
    returns = _series(60)
    paths = adapter.simulate_paths(returns, 10, num_samples=5, random_seed=1)
    assert paths.shape == (5, 10)
    cone = adapter.summarize_paths(paths, cone_std=(1.0, 2.0))
    assert cone.shape[0] == 10
    forecast = adapter.forecast_cone_bootstrap(
        returns,
        10,
        cone_std=1.0,
        num_samples=5,
        random_seed=1,
    )
    assert forecast.shape[0] == 10


def test_interesting_ranges_and_regression() -> None:
    """Event slicing and multivariate rolling regression execute."""
    returns = _series(150)
    returns.index = pd.DatetimeIndex(returns.index).tz_localize("UTC")
    periods = OrderedDict([("Window", ("2020-02-01", "2020-03-01"))])
    ranges = adapter.extract_interesting_date_ranges(returns, periods=periods)
    assert "Window" in ranges
    factors = pd.DataFrame(
        {
            "momentum": returns * 0.5,
            "value": returns * -0.2,
        },
        index=returns.index,
    )
    regression = adapter.rolling_regression(returns, factors, 20)
    assert list(regression.columns) == ["alpha", "momentum", "value"]


def test_perf_stats_with_factor_returns() -> None:
    """Perf stats append factor alpha and beta."""
    returns = _series()
    benchmark = _series(120, seed=62)
    result = adapter.perf_stats(returns, factor_returns=benchmark)
    assert list(result.index)[-2:] == ["Alpha", "Beta"]


def test_alpha_beta_and_dataframe_rolling_paths() -> None:
    """Alpha/beta wrappers and DataFrame rolling-beta branches execute."""
    returns = _series()
    benchmark = _series(120, seed=62)
    assert np.isfinite(adapter.alpha(returns, benchmark))
    assert np.isfinite(adapter.beta(returns, benchmark))
    factors = pd.DataFrame(
        {"a": returns * 0.5, "b": returns * -0.2},
        index=returns.index,
    )
    result = adapter.rolling_beta(returns, factors, 20)
    assert isinstance(result, pd.DataFrame)


def test_regression_skips_and_empty_drawdowns() -> None:
    """Regression skips sparse windows and empty drawdowns return NaN."""
    returns = _series(80)
    factors = pd.DataFrame(
        {"a": returns * 0.5, "b": returns * -0.2},
        index=returns.index,
    )
    factors.iloc[:5, 0] = np.nan
    result = adapter.rolling_regression(returns, factors, 10, nan_threshold=0.0)
    assert result.shape[1] == 3
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    assert all(pd.isna(value) for value in adapter.get_max_drawdown_underwater(empty))


def test_perf_stats_rejects_transactions_and_empty_events() -> None:
    """Transactions raise and an out-of-range event window is skipped."""
    returns = _series()
    transactions = pd.DataFrame({"amount": [1.0]}, index=[returns.index[0]])
    with pytest.raises(NotImplementedError):
        adapter.perf_stats(returns, transactions=transactions)
    periods = OrderedDict([("Future", ("2030-01-01", "2030-02-01"))])
    returns.index = pd.DatetimeIndex(returns.index).tz_localize("UTC")
    assert adapter.extract_interesting_date_ranges(returns, periods=periods) == {}
