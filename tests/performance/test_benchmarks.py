"""Report-only benchmarks against the upstream oracles.

All data is deterministic synthetic data.  The tests print medians and the
versions used for the comparison; they never assert timing thresholds.
"""

from __future__ import annotations

import platform
import statistics
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import empyrical as upstream_empyrical
import ffn as upstream_ffn
import numpy as np
import pandas as pd
import pyfolio as upstream_pyfolio
import pytest
import quantstats as upstream_quantstats

import metriq
import metriq as mq
from metriq.adapters import empyrical as empyrical_adapter
from metriq.adapters import ffn as ffn_adapter
from metriq.adapters import pyfolio as pyfolio_adapter
from metriq.adapters import quantstats as quantstats_adapter
from metriq.core import drawdown as core_drawdown
from metriq.core import metrics as core_metrics

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [
    pytest.mark.performance,
    pytest.mark.filterwarnings("ignore::UserWarning"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning"),
]

_N_OBS = 5 * 252
_REPEATS = 7


@dataclass(frozen=True, slots=True)
class MarketData:
    """Deterministic inputs shared by every benchmark case."""

    returns: np.ndarray
    prices: np.ndarray
    dates: np.ndarray
    index: pd.DatetimeIndex
    nav: pd.Series
    return_series: pd.Series
    benchmark: pd.Series


@pytest.fixture(scope="module")
def market() -> MarketData:
    """Build a deterministic five-year daily sample."""
    rng = np.random.default_rng(20240101)
    returns = rng.normal(0.0004, 0.009, _N_OBS)
    prices = 100.0 * np.cumprod(1.0 + returns)
    index = pd.bdate_range("2019-01-02", periods=_N_OBS)
    benchmark = pd.Series(
        rng.normal(0.0002, 0.008, _N_OBS),
        index=index,
        name="Benchmark",
    )
    return MarketData(
        returns=returns,
        prices=prices,
        dates=index.to_numpy(dtype="datetime64[ns]"),
        index=index,
        nav=pd.Series(prices, index=index, name="NAV"),
        return_series=pd.Series(returns, index=index, name="Strategy"),
        benchmark=benchmark,
    )


def _median_seconds(workload: Callable[[], object], repeats: int = _REPEATS) -> float:
    """Run one warm-up pass, then report the median of repeated runs."""
    workload()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        workload()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def _report(label: str, elapsed: float, reference: float | None = None) -> None:
    """Print a median, optionally next to an upstream median and ratio."""
    columns = [f"{label}: {elapsed * 1000:.2f} ms"]
    if reference is not None:
        columns.append(f"upstream: {reference * 1000:.2f} ms")
        columns.append(f"ratio: {reference / elapsed:.2f}x")
    print(" | ".join(columns))


def _core_workload(market: MarketData) -> None:
    """Exercise the numpy-only engine directly."""
    core_metrics.cagr(market.prices, market.dates, kind="prices")
    core_metrics.volatility(market.returns)
    core_metrics.sharpe(market.returns)
    core_metrics.sortino(market.returns)
    core_drawdown.drawdown_result(market.prices, market.dates)


def _official_workload(market: MarketData) -> None:
    """Exercise the official prepare-and-metrics layer."""
    prepared = mq.metrics(market.prices, dates=market.dates, kind="prices")
    prepared.cagr()
    prepared.volatility()
    prepared.sharpe()
    prepared.sortino()
    prepared.max_drawdown()
    prepared.drawdown()


def _ffn_adapter_workload(market: MarketData) -> None:
    """Build the full ffn-compatible performance container."""
    ffn_adapter.calc_perf_stats(market.nav)


def _ffn_upstream_workload(market: MarketData) -> None:
    """Build the upstream ffn performance container."""
    upstream_ffn.calc_perf_stats(market.nav)


def _quantstats_adapter_workload(market: MarketData) -> None:
    """Exercise the quantstats numeric subset and basic metrics table."""
    quantstats_adapter.stats.cagr(market.return_series)
    quantstats_adapter.stats.volatility(market.return_series)
    quantstats_adapter.stats.sharpe(market.return_series)
    quantstats_adapter.stats.sortino(market.return_series)
    quantstats_adapter.stats.max_drawdown(market.return_series)
    quantstats_adapter.stats.metrics_table(market.return_series)


def _quantstats_upstream_workload(market: MarketData) -> None:
    """Run the same numeric subset through quantstats 0.0.86."""
    upstream_quantstats.stats.cagr(market.return_series)
    upstream_quantstats.stats.volatility(market.return_series)
    upstream_quantstats.stats.sharpe(market.return_series)
    upstream_quantstats.stats.sortino(market.return_series)
    upstream_quantstats.stats.max_drawdown(market.return_series)
    upstream_quantstats.reports.metrics(market.return_series, display=False)


def _empyrical_adapter_workload(market: MarketData) -> None:
    """Exercise the empyrical numeric subset."""
    empyrical_adapter.annual_return(market.return_series)
    empyrical_adapter.sharpe_ratio(market.return_series)
    empyrical_adapter.sortino_ratio(market.return_series)
    empyrical_adapter.downside_risk(market.return_series)
    empyrical_adapter.capture(market.return_series, market.benchmark)
    empyrical_adapter.roll_sharpe_ratio(market.return_series, 60)


def _empyrical_upstream_workload(market: MarketData) -> None:
    """Run the same subset through upstream empyrical 0.7.3."""
    upstream_empyrical.annual_return(market.return_series)
    upstream_empyrical.sharpe_ratio(market.return_series)
    upstream_empyrical.sortino_ratio(market.return_series)
    upstream_empyrical.downside_risk(market.return_series)
    upstream_empyrical.capture(market.return_series, market.benchmark)
    upstream_empyrical.roll_sharpe_ratio(market.return_series, 60)


def _pyfolio_adapter_workload(market: MarketData) -> None:
    """Exercise the pyfolio numeric timeseries subset."""
    pyfolio_adapter.perf_stats(market.return_series)
    pyfolio_adapter.rolling_beta(market.return_series, market.benchmark, 60)
    pyfolio_adapter.gen_drawdown_table(market.return_series)


def _pyfolio_upstream_workload(market: MarketData) -> None:
    """Run the same subset through upstream pyfolio 0.10.2."""
    upstream_pyfolio.timeseries.perf_stats(market.return_series)
    upstream_pyfolio.timeseries.rolling_beta(market.return_series, market.benchmark, 60)
    upstream_pyfolio.timeseries.gen_drawdown_table(market.return_series)


def _versions() -> dict[str, str]:
    """Collect the environment versions relevant to the comparison."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "metriq": metriq.__version__,
        "ffn": upstream_ffn.__version__,
        "empyrical": upstream_empyrical.__version__,
        "pyfolio": upstream_pyfolio.__version__,
        "quantstats": upstream_quantstats.__version__,
    }


def test_environment_versions() -> None:
    """Print the versions behind the benchmark numbers."""
    versions = _versions()
    print(" | ".join(f"{name} {value}" for name, value in versions.items()))


def test_core_metrics_benchmark(market: MarketData) -> None:
    """Report the core engine median for a metrics bundle."""
    _report("core engine", _median_seconds(lambda: _core_workload(market)))


def test_official_api_benchmark(market: MarketData) -> None:
    """Report the official prepare-and-metrics median."""
    _report("official API", _median_seconds(lambda: _official_workload(market)))


def test_ffn_adapter_benchmark(market: MarketData) -> None:
    """Report the ffn adapter median next to upstream ffn 1.4.1."""
    adapter = _median_seconds(lambda: _ffn_adapter_workload(market))
    upstream = _median_seconds(lambda: _ffn_upstream_workload(market))
    _report("ffn adapter", adapter, upstream)


def test_quantstats_adapter_benchmark(market: MarketData) -> None:
    """Report the quantstats adapter median next to upstream quantstats 0.0.86."""
    adapter = _median_seconds(lambda: _quantstats_adapter_workload(market))
    upstream = _median_seconds(
        lambda: _quantstats_upstream_workload(market),
        repeats=3,
    )
    _report("quantstats adapter", adapter, upstream)


def test_empyrical_adapter_benchmark(market: MarketData) -> None:
    """Report the empyrical adapter median next to upstream empyrical 0.7.3."""
    adapter = _median_seconds(lambda: _empyrical_adapter_workload(market))
    upstream = _median_seconds(lambda: _empyrical_upstream_workload(market))
    _report("empyrical adapter", adapter, upstream)


def test_pyfolio_adapter_benchmark(market: MarketData) -> None:
    """Report the pyfolio adapter median next to upstream pyfolio 0.10.2."""
    adapter = _median_seconds(lambda: _pyfolio_adapter_workload(market))
    upstream = _median_seconds(lambda: _pyfolio_upstream_workload(market))
    _report("pyfolio adapter", adapter, upstream)
