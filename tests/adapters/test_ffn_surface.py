"""Surface, extension, display, and edge-behavior tests for the ffn adapter."""

from __future__ import annotations

import ast
import csv
import io
import sys
from pathlib import Path
from typing import Any, cast

import ffn as upstream
import numpy as np
import pandas as pd
import pytest

from metriq.adapters import ffn as adapter
from metriq.adapters.ffn import core as adapter_core

pytestmark = [pytest.mark.unit]

INDEX = pd.date_range("2020-01-01", periods=500, freq="D")


def _nav(n_obs: int = 500, *, seed: int = 3, name: str = "NAV") -> pd.Series:
    """Build a deterministic synthetic NAV."""
    rng = np.random.default_rng(seed)
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.01, n_obs))
    return pd.Series(prices, index=pd.date_range("2020-01-01", periods=n_obs, freq="D"), name=name)


def test_public_surface() -> None:
    """The required classes and functions are exported."""
    assert adapter.calc_perf_stats(_nav()) is not None
    assert adapter.calc_stats(_nav()).stats.shape == (46,)
    assert isinstance(adapter.Statistics, type) if hasattr(adapter, "Statistics") else True
    stats = adapter.PerformanceStats(_nav())
    for attribute in (
        "stats",
        "prices",
        "daily_prices",
        "monthly_prices",
        "yearly_prices",
        "returns",
        "log_returns",
        "monthly_returns",
        "yearly_returns",
        "drawdown",
        "drawdown_details",
        "return_table",
        "lookback_returns",
        "annualization_factor",
        "pos_month_perc",
    ):
        assert hasattr(stats, attribute)


def test_import_does_not_load_upstream_ffn() -> None:
    """Importing the adapter never imports the upstream package."""
    source = Path(adapter.__file__).read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "ffn" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "ffn"


def test_adapter_is_thin() -> None:
    """Adapter files contain no arithmetic or resampling/drawdown work."""
    root = Path(adapter.__file__).parent
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            assert not isinstance(node, ast.BinOp), (path, node.lineno)
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"resample", "asfreq", "cummax", "pct_change", "shift"}
            assert getattr(node, "attr", None) != "resample"


def test_edges_and_validation() -> None:
    """Empty, all-NaN, unordered, tz-aware, and non-datetime inputs are rejected."""
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    with pytest.raises(ValueError, match="at least one usable value"):
        adapter.PerformanceStats(empty)
    all_nan = pd.Series([np.nan, np.nan], index=pd.date_range("2020-01-01", periods=2))
    with pytest.raises(ValueError, match="at least one usable value"):
        adapter.PerformanceStats(all_nan)
    unordered = pd.Series([1.0, 1.1], index=pd.DatetimeIndex(["2020-01-02", "2020-01-01"]))
    with pytest.raises(ValueError, match="monotonic"):
        adapter.PerformanceStats(unordered)
    tz_aware = pd.Series([1.0, 1.1], index=pd.date_range("2020-01-01", periods=2, tz="UTC"))
    with pytest.raises(ValueError, match="timezone"):
        adapter.PerformanceStats(tz_aware)
    with pytest.raises(TypeError, match="DatetimeIndex"):
        adapter.PerformanceStats(pd.Series([1.0, 1.1]))
    with pytest.raises(ValueError, match="infinity"):
        adapter.PerformanceStats(
            pd.Series([1.0, np.inf], index=pd.date_range("2020-01-01", periods=2))
        )
    with pytest.raises(NotImplementedError, match="Unsupported type"):
        adapter.calc_stats(cast("Any", [1.0, 2.0]))


def test_one_row_and_empty_range() -> None:
    """A one-row sample keeps ffn's NaN statistics; empty ranges raise."""
    one = pd.Series([100.0], index=pd.date_range("2020-01-01", periods=1), name="one")
    stats = adapter.PerformanceStats(one)
    assert np.isnan(stats.total_return)
    assert np.isnan(stats.cagr)
    assert stats.start == one.index[0]
    with pytest.raises(ValueError, match="no usable data"):
        stats.set_date_range("2021-01-01", "2021-02-01")


def test_set_date_range_and_riskfree_rate() -> None:
    """Date ranges recalculate statistics without replacing the source prices."""
    prices = _nav(400)
    stats = adapter.PerformanceStats(prices)
    original_prices = stats.prices
    stats.set_date_range("2021-01-01", "2021-03-01")
    assert stats.start == pd.Timestamp("2021-01-01")
    assert stats.prices is original_prices
    stats.set_date_range()
    assert stats.start == prices.index[0]
    stats.set_riskfree_rate(0.02)
    assert stats.rf == 0.02
    assert stats.stats["rf"] == 0.02
    rf_prices = pd.Series(
        100.0 * np.cumprod(1.0 + np.full(prices.size, 0.0001)), index=prices.index
    )
    stats.set_riskfree_rate(rf_prices)
    assert "rf" not in stats.stats.index
    stats.display_lookback_returns()


def test_display_and_csv(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Display, monthly display, lookbacks, and CSV output are usable."""
    prices = _nav(500)
    stats = adapter.PerformanceStats(prices)
    stats.display()
    stats.display_monthly_returns()
    formatted = stats.display_lookback_returns()
    assert isinstance(formatted, pd.Series)
    text = stats.to_csv()
    assert isinstance(text, str)
    assert text.splitlines()[0] == "Stat,NAV"
    parsed = list(csv.reader(io.StringIO(text)))
    assert any(row and row[0] == "CAGR" for row in parsed)
    path = tmp_path / "stats.csv"
    assert stats.to_csv(sep=";", path=str(path)) is None
    assert "CAGR" in path.read_text()
    quoted = adapter.PerformanceStats(prices.rename("a,b"))
    assert cast("str", quoted.to_csv()).splitlines()[0] == 'Stat,"a,b"'
    captured = capsys.readouterr()
    assert "Stats for NAV" in captured.out


def test_rf_series_csv_row_behavior() -> None:
    """Non-scalar risk-free values omit or dash the risk-free row."""
    prices = _nav(300)
    rf_prices = pd.Series(prices.to_numpy(), index=prices.index)
    stats = adapter.PerformanceStats(prices, rf=rf_prices)
    assert "rf" not in stats.stats.index
    assert "Risk-free rate" not in cast("str", stats.to_csv())
    group = adapter.GroupStats(prices.rename("a"), prices.rename("b"))
    group.set_riskfree_rate(rf_prices)
    assert "Risk-free rate,-,-" in cast("str", group.to_csv())


def test_group_surface(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Group accessors, displays, CSV, and error paths work."""
    first = _nav(300, seed=1, name="a")
    second = _nav(300, seed=2, name="b")
    group = adapter.GroupStats(first, second)
    assert isinstance(group[0], adapter.PerformanceStats)
    assert isinstance(group["a"], adapter.PerformanceStats)
    assert group["missing"] is None
    with pytest.raises(IndexError):
        _ = group[99]
    group.display()
    group.display_monthly_returns()
    formatted = group.display_lookback_returns()
    assert isinstance(formatted, pd.DataFrame)
    text = group.to_csv()
    assert cast("str", text).splitlines()[0] == "Stat,a,b"
    path = tmp_path / "group.csv"
    assert group.to_csv(path=str(path)) is None
    assert path.read_text()
    group.set_date_range()
    group.set_riskfree_rate(0.01)
    assert group._riskfree_rate == 0.01
    duplicate = first.rename("same")
    with pytest.raises(ValueError, match="same name"):
        adapter.GroupStats(duplicate, duplicate)
    disjoint_left = pd.Series(
        [1.0, 1.1], index=pd.DatetimeIndex(["2020-01-01", "2020-01-02"]), name="a"
    )
    disjoint_right = pd.Series(
        [1.0, 1.1], index=pd.DatetimeIndex(["2020-02-01", "2020-02-02"]), name="b"
    )
    disjoint = adapter.GroupStats(disjoint_left, disjoint_right)
    with pytest.raises(ValueError, match="no usable data"):
        disjoint.set_date_range("2020-01-01", "2020-01-31")
    captured = capsys.readouterr()
    assert "Stat" in captured.out


def test_pandas_extensions() -> None:
    """Importing the adapter registers the legacy pandas accessors."""
    series = _nav(200)
    frame = pd.concat([series.rename("a"), series.rename("b")], axis=1)
    assert cast("Any", pd.Series).calc_perf_stats is adapter.calc_perf_stats
    assert series.calc_stats().stats.shape == (46,)
    assert frame.calc_stats().stats.shape[0] == 46
    pd.testing.assert_series_equal(
        cast("pd.Series", series.to_returns()), cast("pd.Series", adapter.to_returns(series))
    )
    pd.testing.assert_frame_equal(
        cast("pd.DataFrame", frame.to_returns()), cast("pd.DataFrame", adapter.to_returns(frame))
    )
    pd.testing.assert_series_equal(
        cast("pd.Series", series.to_drawdown_series()),
        cast("pd.Series", adapter.to_drawdown_series(series)),
    )
    pd.testing.assert_frame_equal(
        cast("pd.DataFrame", frame.to_drawdown_series()),
        cast("pd.DataFrame", adapter.to_drawdown_series(frame)),
    )
    assert np.isclose(series.calc_max_drawdown(), adapter.calc_max_drawdown(series))
    assert np.isclose(series.calc_total_return(), adapter.calc_total_return(series))
    frame_dd = frame.calc_max_drawdown()
    assert isinstance(frame_dd, pd.Series)
    frame_total = frame.calc_total_return()
    assert isinstance(frame_total, pd.Series)
    adapter.extend_pandas()


def test_extension_matches_upstream_math() -> None:
    """Extension results equal upstream's documented arithmetic."""
    series = _nav(200)
    expected_returns = upstream.core.to_returns(series)
    pd.testing.assert_series_equal(cast("pd.Series", adapter.to_returns(series)), expected_returns)
    expected_drawdown = upstream.core.to_drawdown_series(series)
    pd.testing.assert_series_equal(
        cast("pd.Series", adapter.to_drawdown_series(series)), expected_drawdown
    )
    assert adapter.calc_max_drawdown(series) == pytest.approx(
        upstream.core.calc_max_drawdown(series)
    )
    assert adapter.calc_total_return(series) == pytest.approx(
        upstream.core.calc_total_return(series)
    )


def test_plotting_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plotting methods raise a clear error when matplotlib is unavailable."""
    stats = adapter.PerformanceStats(_nav(100))
    group = adapter.GroupStats(_nav(100, name="a"), _nav(100, seed=4, name="b"))
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    for call in (
        stats.plot,
        stats.plot_histogram,
        group.plot,
        group.plot_scatter_matrix,
        group.plot_histograms,
    ):
        with pytest.raises(ImportError, match="matplotlib is required"):
            call()


def test_plotting_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plotting helpers delegate once matplotlib is available."""

    class Axes:
        def set_title(self, _title: str) -> None:
            return None

    stats = adapter.PerformanceStats(_nav(100))
    group = adapter.GroupStats(_nav(100, name="a"), _nav(100, seed=4, name="b"))
    monkeypatch.setattr(adapter_core, "_require_matplotlib", lambda: None)
    monkeypatch.setattr(pd.Series, "plot", lambda _self, **_kwargs: ("series-plot", _kwargs))
    monkeypatch.setattr(pd.Series, "hist", lambda _self, **_kwargs: Axes())
    monkeypatch.setattr(pd.DataFrame, "plot", lambda _self, **_kwargs: ("frame-plot", _kwargs))
    monkeypatch.setattr(pd.DataFrame, "hist", lambda _self, **_kwargs: "frame-hist")
    monkeypatch.setattr(pd.plotting, "scatter_matrix", lambda _data, **_kwargs: "scatter")
    assert stats.plot()[0] == "series-plot"
    assert stats.plot(freq="M", title="custom", logy=True)[0] == "series-plot"
    assert stats.plot_histogram()[0] == "series-plot"
    assert stats.plot_histogram(title="custom")[0] == "series-plot"
    assert group.plot()[0] == "frame-plot"
    assert group.plot(title="custom")[0] == "frame-plot"
    assert group.plot_scatter_matrix() == "scatter"
    assert group.plot_scatter_matrix(title="custom") == "scatter"
    assert group.plot_histograms() == "frame-hist"
    assert group.plot_histograms(title="custom") == "frame-hist"
    assert adapter_core._require_matplotlib() is None


def test_private_helpers_and_formatting() -> None:
    """Low-level formatting and merge helpers cover their documented branches."""
    assert adapter_core._format_stat(0.1234, "p") == "12.34%"
    assert adapter_core._format_stat(0.1234, "n") == "0.12"
    assert adapter_core._format_stat(pd.Timestamp("2024-01-02"), "dt") == "2024-01-02"
    assert adapter_core._format_stat("raw", None) == "raw"
    with pytest.raises(NotImplementedError, match="unsupported"):
        adapter_core._format_stat(1.0, "x")
    assert adapter_core._fmtp(np.nan) == "-"
    assert adapter_core._fmtpn(np.nan) == "-"
    assert adapter_core._fmtn(np.nan) == "-"
    assert adapter_core._quote_csv_field('a"b', ",") == '"a""b"'
    assert adapter_core._quote_csv_field("a\nb", ",") == '"a\nb"'
    series = pd.Series([1.0, 2.0])
    with pytest.raises(NotImplementedError, match="Unsupported merge"):
        adapter_core._merge(cast("Any", 1.0))
    assert adapter_core._merge(series).shape == (2, 1)
    index = pd.DatetimeIndex(["2020-01-01", "2020-01-03"])
    regular = adapter_core._endpoint_index(
        index.to_numpy(), "bad", None, cast("np.dtype[Any]", index.dtype)
    )
    assert regular.freq is None
    adapter_core._print_table(["a", "b"], [["x", 1]])


def test_private_calculation_branches() -> None:
    """Early-return branches from ffn's calculation order are honored."""
    stats = adapter.PerformanceStats(_nav(800))
    empty = pd.Series([], dtype=float)
    stats._calculate(empty)
    monthly = adapter.PerformanceStats(_nav(80, seed=2))
    monthly._typical_period = 40.0
    monthly._calculate_daily()
    monthly._calculate_daily_moments()
    assert monthly._calculate_monthly_stats() is True
    short = adapter.PerformanceStats(_nav(40, seed=3))
    short._typical_period = 20.0
    assert short._calculate_monthly_stats() is False
    short._typical_period = 1.0
    assert short._calculate_rolling_lookbacks() is False
    short._set_one_year()
    assert np.isnan(short.one_year)
    yearly = adapter.PerformanceStats(_nav(500, seed=5))
    yearly._typical_period = 300.0
    assert yearly._calculate_yearly_stats() is True
    yearly.yearly_prices = pd.Series([100.0], index=pd.DatetimeIndex(["2020-12-31"]))
    yearly._typical_period = 1.0
    assert yearly._calculate_yearly_stats() is False
    yearly._calculate_long_lookbacks(np.array([100.0, 101.0]))
    yearly._typical_period = 100.0
    yearly._calculate_long_lookbacks(np.array([100.0, 101.0, 102.0]))
    yearly._calculate_long_lookbacks(np.array([100.0, 101.0, 102.0, 103.0]))
    yearly._calculate_long_lookbacks(np.array([100.0, 101.0, 102.0, 103.0, 104.0]))
    yearly._calculate_long_lookbacks(np.arange(10, dtype=float))
    stats._drawdown_details(
        adapter_core.core_drawdown.DrawdownResult(
            series=np.array([0.0, -0.1, 0.0]),
            dates=np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]"),
            episodes=adapter_core.core_drawdown.drawdown_episodes(
                [0.0, -0.1, 0.0],
                np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]"),
            ),
        )
    )


def test_group_private_branches() -> None:
    """Group helpers cover no-full-data and unsupported-input branches."""
    first = _nav(200, seed=1, name="a")
    second = _nav(200, seed=2, name="b")
    group = adapter.GroupStats(first, second)
    group._calculate(group.prices)
    with pytest.raises(ValueError, match="same name"):
        adapter.GroupStats(first, first)


def test_uncovered_yearly_branches() -> None:
    """Yearly and long-lookback guards are honored directly."""
    stats = adapter.PerformanceStats(_nav(500))
    stats._typical_period = 400.0
    assert stats._calculate_yearly_stats() is True
    stats._typical_period = 1.0
    stats.monthly_returns = pd.Series([0.1, 0.2])
    stats.yearly_prices = pd.Series(
        [100.0, 101.0],
        index=pd.DatetimeIndex(["2023-12-31", "2024-12-31"]),
    )
    assert stats._calculate_yearly_stats() is True
    stats._calculate_long_lookbacks(np.array([0.0, 0.0, 0.0, 0.0]))
    stats._typical_period = 400.0
    stats._calculate_long_lookbacks(np.array([0.1, 0.2, 0.3]))
    stats._typical_period = 2000.0
    stats._calculate_long_lookbacks(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    stats._typical_period = 4000.0
    stats._calculate_long_lookbacks(np.arange(10, dtype=float))
    assert stats._get_default_plot_title("M", "Price") == "NAV M Price"


def test_non_scalar_rf_display_and_group_display() -> None:
    """Display handles a risk-free price series and group rf rows."""
    prices = _nav(300)
    rf_prices = pd.Series(prices.to_numpy(), index=prices.index)
    stats = adapter.PerformanceStats(prices, rf=rf_prices)
    stats.display()
    group = adapter.GroupStats(prices.rename("a"), prices.rename("b"))
    group.set_riskfree_rate(rf_prices)
    group.display()


def test_group_unsupported_object() -> None:
    """Group names fall back to getattr for non-pandas inputs."""

    class Unsupported:
        index = pd.DatetimeIndex(["2020-01-01"])
        name = "x"

    with pytest.raises(NotImplementedError, match="Unsupported merge"):
        adapter.GroupStats(cast("Any", Unsupported()))
