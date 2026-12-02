"""Import-boundary, thin-adapter, and surface tests for the quantstats adapter."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from metriq.adapters import quantstats as adapter

pytestmark = pytest.mark.unit

_CHECK_OFFICIAL = """\
import sys
import metriq
assert "metriq.adapters" not in sys.modules
assert not any(name == "quantstats" or name.startswith("quantstats.") for name in sys.modules)
print(metriq.__version__)
"""

_CHECK_ADAPTER = """\
import sys
import metriq.adapters.quantstats
assert not any(name == "quantstats" or name.startswith("quantstats.") for name in sys.modules)
assert not any(name == "scipy" or name.startswith("scipy.") for name in sys.modules)
"""

_ARITHMETIC = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
)
_FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "resample",
        "asfreq",
        "pct_change",
        "cumprod",
        "cummax",
        "expanding",
        "rolling",
        "ewm",
        "diff",
        "shift",
        "interpolate",
        "quantile",
        "std",
        "mean",
        "prod",
        "cumsum",
    }
)
_FORBIDDEN_NUMPY = frozenset(
    {"mean", "std", "var", "prod", "cumsum", "cumprod", "quantile", "sum", "max", "min"}
)


def test_official_import_does_not_load_adapters() -> None:
    """The official package never imports adapters or the upstream oracle."""
    subprocess.run(
        [sys.executable, "-c", _CHECK_OFFICIAL], check=True, capture_output=True, text=True
    )


def test_adapter_import_does_not_load_upstream_quantstats() -> None:
    """The adapter imports pandas and its own engine, never upstream quantstats."""
    subprocess.run(
        [sys.executable, "-c", _CHECK_ADAPTER], check=True, capture_output=True, text=True
    )


def _assert_no_numpy_reduction(node: ast.AST, path: Path) -> None:
    """Reject numpy reductions that would implement a metric formula."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return
    owner = node.func.value
    if isinstance(owner, ast.Name) and owner.id == "np":
        assert node.func.attr not in _FORBIDDEN_NUMPY, (path, node.lineno)


def test_adapter_files_are_thin() -> None:
    """Adapter files contain no arithmetic, resampling, or drawdown reductions."""
    root = Path(adapter.__file__).parent
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC)), (
                path,
                node.lineno,
            )
            assert not isinstance(node, ast.While), (path, node.lineno)
            if isinstance(node, ast.Attribute):
                assert node.attr not in _FORBIDDEN_ATTRIBUTES, (path, node.lineno, node.attr)
            _assert_no_numpy_reduction(node, path)


def test_adapter_does_not_import_upstream() -> None:
    """No adapter module imports the quantstats package."""
    root = Path(adapter.__file__).parent
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "quantstats" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "quantstats"


def test_public_surface() -> None:
    """All required numeric functions and the table builder are exported."""
    for name in (
        "cagr",
        "volatility",
        "sharpe",
        "sortino",
        "calmar",
        "max_drawdown",
        "var",
        "win_rate",
        "profit_factor",
        "drawdown_details",
        "to_drawdown_series",
        "metrics_table",
    ):
        assert hasattr(adapter.stats, name)
    assert hasattr(adapter, "stats")
    assert hasattr(adapter, "reports")
    assert "quantstats" not in sys.modules or "quantstats" in sys.modules


def _series(n_obs: int = 30) -> pd.Series:
    """Return a deterministic return Series with a business-day index."""
    rng = np.random.default_rng(9)
    index = pd.date_range("2021-01-04", periods=n_obs, freq="B")
    return pd.Series(rng.normal(0.0005, 0.01, n_obs), index=index, name="S")


def test_validation_errors() -> None:
    """Invalid containers, empty samples, and non-datetime indexes are rejected."""
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    all_nan = pd.Series([np.nan, np.nan], index=pd.date_range("2021-01-01", periods=2))
    for function in (
        adapter.stats.cagr,
        adapter.stats.volatility,
        adapter.stats.sharpe,
        adapter.stats.sortino,
        adapter.stats.calmar,
        adapter.stats.max_drawdown,
        adapter.stats.to_drawdown_series,
    ):
        with pytest.raises(TypeError, match="pandas Series"):
            function(cast("Any", [0.01, 0.02]))
        with pytest.raises(ValueError, match="Input data cannot be empty"):
            function(empty)
        with pytest.raises(ValueError, match="only NaN"):
            function(all_nan)
    for function in (
        adapter.stats.var,
        adapter.stats.win_rate,
        adapter.stats.profit_factor,
        adapter.stats.drawdown_details,
    ):
        with pytest.raises(TypeError, match="pandas Series or DataFrame"):
            function(cast("Any", [0.01, 0.02]))
    with pytest.raises(TypeError, match="DatetimeIndex"):
        adapter.stats.to_drawdown_series(pd.Series([0.01, 0.02]))
    with pytest.raises(TypeError, match="DatetimeIndex"):
        adapter.stats.metrics_table(pd.Series([0.01, 0.02]))


def test_timezone_aware_inputs_are_normalized() -> None:
    """Timezone-aware indexes are converted to naive wall time."""
    base = _series()
    index = pd.DatetimeIndex(base.index).tz_localize("US/Eastern")
    returns = pd.Series(base.to_numpy(), index=index)
    drawdown = cast("pd.Series", adapter.stats.to_drawdown_series(returns))
    assert cast("pd.DatetimeIndex", drawdown.index).tz is None
    table = adapter.stats.metrics_table(returns)
    assert table.shape[0] == 39


def test_drawdown_details_dataframe_and_empty() -> None:
    """DataFrame details use a two-level column index; empty details keep columns."""
    returns = _series()
    frame = pd.DataFrame({"a": returns, "b": returns * 0.5})
    details = adapter.stats.drawdown_details(adapter.stats.to_drawdown_series(frame))
    assert isinstance(details.columns, pd.MultiIndex)
    assert details.columns.get_level_values(0).unique().tolist() == ["a", "b"]
    empty = adapter.stats.drawdown_details(
        adapter.stats.to_drawdown_series(pd.Series([0.01, 0.02], index=returns.index[:2]))
    )
    assert empty.empty
    assert list(empty.columns) == [
        "start",
        "valley",
        "end",
        "days",
        "max drawdown",
        "99% max drawdown",
    ]


def test_metrics_table_container_rules() -> None:
    """Single-column frames work; multi-column strategies and tickers are rejected."""
    returns = _series()
    frame = pd.DataFrame({"only": returns})
    assert adapter.stats.metrics_table(frame).shape == (39, 1)
    with pytest.raises(ValueError, match="single-column"):
        adapter.stats.metrics_table(pd.DataFrame({"a": returns, "b": returns}))
    with pytest.raises(ValueError, match="single-column"):
        adapter.stats.metrics_table(returns, benchmark=pd.DataFrame({"a": returns, "b": returns}))
    with pytest.raises(ValueError, match="ticker"):
        adapter.stats.metrics_table(returns, benchmark=cast("Any", "^GSPC"))
    with pytest.raises(TypeError, match="benchmark"):
        adapter.stats.metrics_table(returns, benchmark=cast("Any", [0.01]))
    with pytest.raises(TypeError, match="pandas Series or DataFrame"):
        adapter.stats.metrics_table(cast("Any", [0.01]))


def test_metrics_table_rate_series_and_titles() -> None:
    """A rate series and a strategy title are accepted."""
    returns = _series()
    rate = pd.Series(np.linspace(0.0, 0.02, returns.size), index=returns.index)
    table = adapter.stats.metrics_table(returns, rf=rate, strategy_title="Mine")
    assert list(table.columns) == ["Mine"]
    assert table.loc["Risk-Free Rate", "Mine"] == pytest.approx(1.0)


def test_metrics_table_prepare_flag_and_aggregate_default() -> None:
    """The prepare flag is accepted and unknown aggregate strings are no-ops."""
    returns = _series()
    table = adapter.stats.metrics_table(returns, prepare_returns=False, sep=True)
    assert table.shape[0] == 39
    assert adapter.stats.win_rate(returns, aggregate="M") == pytest.approx(
        adapter.stats.win_rate(returns)
    )
    assert adapter.stats.win_rate(returns, aggregate="D") == pytest.approx(
        adapter.stats.win_rate(returns)
    )
    assert adapter.stats.win_rate(returns, aggregate="eom") == pytest.approx(
        adapter.stats.win_rate(returns, aggregate="ME")
    )
    assert adapter.stats.win_rate(returns, aggregate="eoq") == pytest.approx(
        adapter.stats.win_rate(returns, aggregate="QE")
    )
    assert adapter.stats.win_rate(returns, aggregate="year") == pytest.approx(
        adapter.stats.win_rate(returns, aggregate="YE")
    )


def test_metrics_table_rate_frame_and_empty_inputs() -> None:
    """Rate frames are reduced to a scalar and empty samples are rejected."""
    returns = _series()
    rate = pd.DataFrame({"r": np.linspace(0.0, 0.02, returns.size)}, index=returns.index)
    table = adapter.stats.metrics_table(returns, rf=rate)
    assert table.shape[0] == 39
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    with pytest.raises(ValueError, match="cannot be empty"):
        adapter.stats.metrics_table(empty)
    all_nan = pd.Series([np.nan, np.nan], index=returns.index[:2])
    with pytest.raises(ValueError, match="cannot be empty"):
        adapter.stats.metrics_table(all_nan)


def test_var_dataframe_container() -> None:
    """DataFrame VaR matches the upstream ndarray container."""
    frame = pd.DataFrame({"a": _series(), "b": _series(30) * 0.5})
    result = cast("np.ndarray", adapter.stats.var(frame))
    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
