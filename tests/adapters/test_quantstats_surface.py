"""Surface and error-path coverage for the quantstats adapter."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import pytest

from metriq.adapters import quantstats as adapter
from metriq.adapters.quantstats import core as qs_core

pytestmark = pytest.mark.unit


def _series(n_obs: int = 120, seed: int = 71) -> pd.Series:
    """Return a deterministic return series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.01, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Strategy",
    )


def test_lookback_helpers_empty_inputs() -> None:
    """Empty lookback inputs return the documented neutral values."""
    empty_values = np.empty(0)
    empty_dates = np.empty(0, dtype="datetime64[ns]")
    assert qs_core._lookback_return(empty_values, empty_dates, 3, compounded=True) == 0.0
    assert np.isnan(
        qs_core._lookback_cagr(empty_values, empty_dates, 35, compounded=True, annualization=252.0)
    )


def _benchmark(n_obs: int = 120, seed: int = 72) -> pd.Series:
    """Return a deterministic benchmark series."""
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0003, 0.008, n_obs),
        index=pd.bdate_range("2020-01-01", periods=n_obs),
        name="Benchmark",
    )


def test_reports_surface_and_unsupported_paths() -> None:
    """Numeric reports work; HTML and plot paths raise."""
    returns = _series()
    table = adapter.reports.metrics(returns, display=False)
    assert table.shape[0] == 39
    with pytest.raises(NotImplementedError):
        adapter.reports.metrics(returns, display=True)
    for function in (
        adapter.reports.html,
        adapter.reports.full,
        adapter.reports.basic,
        adapter.reports.plots,
    ):
        with pytest.raises(NotImplementedError):
            function(returns)


def test_metrics_table_dataframe_and_options() -> None:
    """The metrics table accepts frames, rate series, titles, and flags."""
    returns = _series()
    frame = pd.DataFrame({"a": returns, "b": returns * 0.7})
    rate = pd.Series(np.linspace(0.0, 0.02, returns.size), index=returns.index)
    with pytest.raises(ValueError, match="single-column"):
        adapter.stats.metrics_table(frame)
    table = adapter.stats.metrics_table(returns, rf=rate, strategy_title="Mine")
    assert list(table.columns) == ["Mine"]
    assert adapter.stats.metrics_table(returns, prepare_returns=False, sep=True).shape[0] == 39
    with pytest.raises(NotImplementedError):
        adapter.stats.metrics_table(returns, mode="bad")
    with pytest.raises(NotImplementedError):
        adapter.stats.metrics_table(returns, display=True)


def test_dataframe_scalar_surface() -> None:
    """Legacy scalar wrappers map over DataFrame columns."""
    returns = _series()
    frame = pd.DataFrame({"a": returns, "b": returns * 0.7 + 0.0001})
    for name in (
        "volatility",
        "sharpe",
        "sortino",
        "win_rate",
        "cagr",
        "calmar",
        "var",
        "profit_factor",
    ):
        result = getattr(adapter.stats, name)(frame)
        assert isinstance(result, (pd.Series, float, np.ndarray))


def test_aggregate_and_prepare_branches() -> None:
    """Aggregate aliases and prepare-return flags execute."""
    returns = _series()
    for aggregate in ("W", "M", "ME", "month", "QE", "quarter", "YE", "year", "D", "bad"):
        adapter.stats.win_rate(returns, aggregate=aggregate)
        adapter.stats.best(returns, aggregate=aggregate)
        adapter.stats.worst(returns, aggregate=aggregate)
    adapter.stats.gain_to_pain_ratio(returns, resolution="M")
    adapter.stats.gain_to_pain_ratio(returns, resolution="Y")
    adapter.stats.gain_to_pain_ratio(returns, resolution="D")


def test_misc_statistics_and_edge_paths() -> None:
    """Miscellaneous stats, smart/probabilistic variants, and errors execute."""
    returns = _series()
    benchmark = _benchmark()
    adapter.stats.pct_rank(returns, 20)
    adapter.stats.outliers(returns)
    adapter.stats.remove_outliers(returns)
    adapter.stats.implied_volatility(returns, annualize=False)
    adapter.stats.smart_sharpe(returns)
    adapter.stats.smart_sortino(returns)
    adapter.stats.probabilistic_ratio(returns, base="sortino")
    adapter.stats.probabilistic_ratio(returns, base="adjusted_sortino")
    with pytest.raises(ValueError, match="invalid base"):
        adapter.stats.probabilistic_ratio(returns, base="bad")
    adapter.stats.treynor_ratio(returns, benchmark)
    adapter.stats.omega(returns)
    adapter.stats.rar(returns)
    adapter.stats.skew(returns, prepare_returns=False)
    adapter.stats.kurtosis(returns, prepare_returns=False)
    adapter.stats.ulcer_performance_index(returns)
    adapter.stats.upi(returns)
    adapter.stats.serenity_index(returns)
    adapter.stats.risk_of_ruin(returns)
    adapter.stats.ror(returns)
    adapter.stats.expected_shortfall(returns)
    adapter.stats.win_loss_ratio(returns)
    adapter.stats.profit_ratio(returns)
    adapter.stats.cpc_index(returns)
    adapter.stats.common_sense_ratio(returns)
    adapter.stats.outlier_win_ratio(returns)
    adapter.stats.outlier_loss_ratio(returns)
    adapter.stats.recovery_factor(returns)
    adapter.stats.risk_return_ratio(returns)
    adapter.stats.kelly_criterion(returns)
    adapter.stats.r2(returns, benchmark, prepare_returns=False)
    adapter.stats.information_ratio(returns, benchmark, prepare_returns=False)
    adapter.stats.greeks(returns, benchmark, prepare_returns=False)
    adapter.stats.rolling_greeks(returns, benchmark, 20, prepare_returns=False)


def test_compare_and_monthly_tables() -> None:
    """Compare and monthly-return containers execute for every aggregate."""
    returns = _series()
    benchmark = _benchmark()
    for aggregate in (None, "M", "Q", "Y"):
        frame = adapter.stats.compare(returns, benchmark, aggregate=aggregate)
        adapter.stats.compare(returns, benchmark, aggregate=aggregate, prepare_returns=False)
        assert list(frame.columns) == ["Benchmark", "Returns", "Multiplier", "Won"]
    monthly = adapter.stats.monthly_returns(returns, eoy=False)
    assert monthly.columns[-1] != "EOY"
    adapter.stats.monthly_returns(returns, compounded=False)


def test_montecarlo_thresholds_and_plot() -> None:
    """Monte Carlo containers expose probabilities and reject plotting."""
    returns = _series(60)
    result = adapter.stats.montecarlo(returns, sims=10, bust=-0.1, goal=0.1, seed=1)
    assert 0.0 <= cast("float", result.bust_probability) <= 1.0
    assert 0.0 <= cast("float", result.goal_probability) <= 1.0
    with pytest.raises(NotImplementedError):
        result.plot()
    plain = adapter.stats.montecarlo(returns, sims=5, seed=1)
    assert plain.bust_probability is None
    assert plain.goal_probability is None
