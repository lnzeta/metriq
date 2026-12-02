"""Golden parity tests against installed quantstats 0.0.86."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import quantstats as upstream

from metriq.adapters import quantstats as adapter

pytestmark = [
    pytest.mark.golden,
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore::UserWarning"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
]


def _returns(
    n_obs: int = 500,
    *,
    start: str = "2019-01-02",
    freq: str = "B",
    seed: int = 11,
    drift: float = 0.0005,
    scale: float = 0.011,
    name: str = "Strategy",
) -> pd.Series:
    """Build a deterministic synthetic return series."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n_obs, freq=freq)
    return pd.Series(rng.normal(drift, scale, n_obs), index=index, name=name)


def _assert_scalar(expected: object, actual: object) -> None:
    """Compare two scalar results, treating NaN as equal."""
    assert not isinstance(expected, (pd.Series, pd.DataFrame, np.ndarray))
    assert not isinstance(actual, (pd.Series, pd.DataFrame, np.ndarray))
    left = float(cast("float", expected))
    right = float(cast("float", actual))
    assert (np.isnan(left) and np.isnan(right)) or np.isclose(left, right, rtol=1e-12, atol=1e-12)


def _assert_series(expected: pd.Series | np.ndarray, actual: object) -> None:
    """Compare a Series or ndarray result."""
    if isinstance(expected, pd.Series):
        assert isinstance(actual, pd.Series)
        assert list(expected.index) == list(actual.index)
        assert np.allclose(
            expected.to_numpy(dtype=float),
            actual.to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    else:
        assert isinstance(actual, np.ndarray)
        assert np.allclose(expected, actual, rtol=1e-12, atol=1e-12, equal_nan=True)


def _call(module: object, name: str, data: object, **kwargs: object) -> object:
    """Call a stats function on the oracle or the adapter."""
    if module is upstream:
        return getattr(upstream.stats, name)(data, **kwargs)
    return getattr(adapter.stats, name)(data, **kwargs)


SCALARS = (
    "cagr",
    "volatility",
    "sharpe",
    "sortino",
    "calmar",
    "max_drawdown",
    "var",
    "win_rate",
    "profit_factor",
)
RF_SCALARS = ("cagr", "sharpe", "sortino")


@pytest.mark.parametrize("name", SCALARS)
def test_scalar_parity_series_and_frame(name: str) -> None:
    """Every numeric subset function matches the oracle for Series and frame input."""
    returns = _returns()
    frame = pd.DataFrame({"a": returns, "b": returns * 0.7 + 0.0002})
    for data in (returns, frame):
        for rf in (0.0, 0.025) if name in RF_SCALARS else (0.0,):
            kwargs = {"rf": rf} if name in RF_SCALARS else {}
            expected = _call(upstream, name, data, **kwargs)
            actual = _call(adapter, name, data, **kwargs)
            if isinstance(expected, (pd.Series, np.ndarray)):
                _assert_series(expected, actual)
            else:
                _assert_scalar(expected, actual)


def test_scalar_parity_options_and_lengths() -> None:
    """Period overrides, smart ratios, and disabling preparation match the oracle."""
    monthly = _returns(60, freq="ME", start="2018-01-31", drift=0.004, scale=0.03)
    assert adapter.stats.cagr(monthly, periods=12) == pytest.approx(
        upstream.stats.cagr(monthly, periods=12)
    )
    assert adapter.stats.volatility(monthly, periods=12, annualize=False) == pytest.approx(
        upstream.stats.volatility(monthly, periods=12, annualize=False)
    )
    returns = _returns(300)
    assert adapter.stats.sharpe(returns, smart=True) == pytest.approx(
        upstream.stats.sharpe(returns, smart=True)
    )
    assert adapter.stats.sortino(returns, smart=True) == pytest.approx(
        upstream.stats.sortino(returns, smart=True)
    )
    assert adapter.stats.calmar(returns, prepare_returns=False) == pytest.approx(
        upstream.stats.calmar(returns, prepare_returns=False)
    )
    assert adapter.stats.win_rate(returns, aggregate="ME") == pytest.approx(
        upstream.stats.win_rate(returns, aggregate="ME")
    )
    assert adapter.stats.win_rate(returns, aggregate="YE") == pytest.approx(
        upstream.stats.win_rate(returns, aggregate="YE")
    )
    assert adapter.stats.win_rate(returns, aggregate="QE") == pytest.approx(
        upstream.stats.win_rate(returns, aggregate="QE")
    )
    assert adapter.stats.win_rate(returns, aggregate="month") == pytest.approx(
        upstream.stats.win_rate(returns, aggregate="month")
    )
    assert adapter.stats.win_rate(returns, aggregate="quarter") == pytest.approx(
        upstream.stats.win_rate(returns, aggregate="quarter")
    )
    assert adapter.stats.profit_factor(returns, prepare_returns=False) == pytest.approx(
        upstream.stats.profit_factor(returns, prepare_returns=False)
    )
    assert adapter.stats.volatility(returns, prepare_returns=False) == pytest.approx(
        upstream.stats.volatility(returns, prepare_returns=False)
    )
    assert adapter.stats.var(returns, prepare_returns=False) == pytest.approx(
        upstream.stats.var(returns, prepare_returns=False)
    )
    assert adapter.stats.win_rate(returns, prepare_returns=False) == pytest.approx(
        upstream.stats.win_rate(returns, prepare_returns=False)
    )
    assert adapter.stats.var(returns, sigma=2, confidence=99) == pytest.approx(
        upstream.stats.var(returns, sigma=2, confidence=99)
    )


def test_drawdown_dataframe_parity() -> None:
    """DataFrame drawdowns and details match the oracle containers."""
    returns = _returns(200, seed=81)
    frame = pd.DataFrame({"a": returns, "b": returns * 0.6 + 0.0001})
    expected = upstream.stats.to_drawdown_series(frame)
    actual = adapter.stats.to_drawdown_series(frame)
    pd.testing.assert_frame_equal(expected, cast("pd.DataFrame", actual))
    expected_details = upstream.stats.drawdown_details(expected)
    actual_details = adapter.stats.drawdown_details(actual)
    pd.testing.assert_frame_equal(expected_details, actual_details)


def test_prices_and_rf_series_parity() -> None:
    """Price-like inputs and an aligned rate series match the oracle."""
    rng = np.random.default_rng(5)
    index = pd.date_range("2020-01-01", periods=200, freq="B")
    prices = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.01, 200)), index=index)
    rate = pd.Series(np.linspace(0.0, 0.03, 200), index=index)
    for name in ("cagr", "volatility", "sharpe", "sortino", "calmar", "max_drawdown", "var"):
        kwargs = {"rf": rate} if name in RF_SCALARS else {}
        expected = _call(upstream, name, prices, **kwargs)
        actual = _call(adapter, name, prices, **kwargs)
        if isinstance(expected, pd.Series):
            _assert_series(expected, actual)
        else:
            _assert_scalar(expected, actual)


EDGE_CASES = {
    "one": lambda idx: pd.Series([0.01], index=idx[:1]),
    "two_negative_first": lambda idx: pd.Series([-0.01, 0.02], index=idx[:2]),
    "two_positive": lambda idx: pd.Series([0.01, 0.02], index=idx[:2]),
    "all_zero": lambda idx: pd.Series(np.zeros(30), index=idx[:30]),
    "nans": lambda idx: pd.Series([0.01, np.nan, -0.02, 0.03, np.nan, 0.01], index=idx[:6]),
    "constant": lambda idx: pd.Series([0.001] * 30, index=idx[:30]),
    "positive_only": lambda idx: pd.Series(np.linspace(0.001, 0.02, 30), index=idx[:30]),
}


@pytest.mark.parametrize("case", sorted(EDGE_CASES))
@pytest.mark.parametrize("name", [*SCALARS, "to_drawdown_series", "drawdown_details"])
def test_scalar_edge_parity(case: str, name: str) -> None:
    """Edge samples either match numerically or both implementations reject them."""
    index = pd.date_range("2020-01-01", periods=40, freq="B")
    returns = EDGE_CASES[case](index)
    if case == "constant" and name == "sharpe":
        pytest.skip("upstream constant-sample Sharpe is numerically unstable")
    try:
        expected = _call(upstream, name, returns)
    except Exception:  # noqa: BLE001
        with pytest.raises((ValueError, ZeroDivisionError), match=r"Input data|division by zero"):
            _call(adapter, name, returns)
        return
    actual = _call(adapter, name, returns)
    if isinstance(expected, pd.Series) and name != "drawdown_details":
        _assert_series(expected, actual)
    elif isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(expected, cast("pd.DataFrame", actual))
    else:
        _assert_scalar(expected, actual)


def test_drawdown_details_parity() -> None:
    """Drawdown details match columns, order, dates, and values exactly."""
    returns = _returns(400, seed=21)
    expected = upstream.stats.drawdown_details(upstream.stats.to_drawdown_series(returns))
    actual = adapter.stats.drawdown_details(adapter.stats.to_drawdown_series(returns))
    pd.testing.assert_frame_equal(expected, actual)
    assert list(actual.columns) == [
        "start",
        "valley",
        "end",
        "days",
        "max drawdown",
        "99% max drawdown",
    ]


def test_to_drawdown_series_parity() -> None:
    """Drawdown series match values, labels, and the series name."""
    returns = _returns(350, seed=22)
    expected = upstream.stats.to_drawdown_series(returns)
    actual = adapter.stats.to_drawdown_series(returns)
    pd.testing.assert_series_equal(expected, cast("pd.Series", actual))


def _assert_table(expected: pd.DataFrame, actual: pd.DataFrame) -> None:
    """Compare two basic metrics tables cell by cell."""
    assert actual.shape == expected.shape
    assert list(actual.index) == list(expected.index)
    assert list(actual.columns) == list(expected.columns)
    assert str(actual.dtypes.to_dict()) == str(expected.dtypes.to_dict())
    for row in expected.index:
        for column in expected.columns:
            left = expected.loc[row, column]
            right = actual.loc[row, column]
            if isinstance(left, str) or isinstance(right, str):
                assert str(left) == str(right), (row, column)
            elif isinstance(left, float) and np.isnan(left):
                assert isinstance(right, float), (row, column)
                assert np.isnan(right), (row, column)
            else:
                assert right == left, (row, column, left, right)


@pytest.mark.parametrize("periods", [60, 250, 500])
@pytest.mark.parametrize("rf", [0.0, 0.025])
@pytest.mark.parametrize("with_benchmark", [False, True])
def test_basic_table_parity(periods: int, rf: float, with_benchmark: bool) -> None:
    """The basic table matches the oracle across lengths, rates, and benchmarks."""
    returns = _returns(periods, seed=31)
    benchmark = _returns(periods, seed=32, drift=0.0002, scale=0.009) if with_benchmark else None
    expected = upstream.reports.metrics(
        returns, benchmark=benchmark, rf=rf, display=False, mode="basic"
    )
    actual = adapter.stats.metrics_table(returns, benchmark=benchmark, rf=rf)
    _assert_table(expected, actual)


def test_basic_table_compounded_false() -> None:
    """The non-compounded table renames the cumulative row and matches values."""
    returns = _returns(240, seed=36)
    benchmark = _returns(240, seed=37, drift=0.0002, scale=0.009)
    expected = upstream.reports.metrics(
        returns, benchmark=benchmark, display=False, compounded=False
    )
    actual = adapter.stats.metrics_table(returns, benchmark=benchmark, compounded=False)
    _assert_table(expected, actual)
    assert "Total Return" in actual.index


def test_basic_table_monthly_and_titles() -> None:
    """Monthly input, custom titles, and a benchmark frame match the oracle."""
    monthly = _returns(72, freq="ME", start="2018-01-31", drift=0.004, scale=0.03)
    benchmark = pd.DataFrame(
        {"bench": _returns(72, freq="ME", start="2018-01-31", seed=41, drift=0.002, scale=0.02)}
    )
    expected = upstream.reports.metrics(
        monthly,
        benchmark=benchmark,
        rf=0.02,
        display=False,
        strategy_title="Mine",
        benchmark_title="Market",
    )
    actual = adapter.stats.metrics_table(
        monthly,
        benchmark=benchmark,
        rf=0.02,
        strategy_title="Mine",
        benchmark_title="Market",
    )
    _assert_table(expected, actual)


def test_basic_table_misaligned_benchmark() -> None:
    """Benchmarks with gaps or a later start align to the strategy dates."""
    returns = _returns(300, seed=51)
    shifted = _returns(280, start="2019-02-15", seed=52, drift=0.0002, scale=0.009)
    gapped = _returns(300, seed=53).drop(_returns(300, seed=53).index[::9])
    for benchmark in (shifted, gapped):
        expected = upstream.reports.metrics(returns, benchmark=benchmark, display=False)
        actual = adapter.stats.metrics_table(returns, benchmark=benchmark)
        _assert_table(expected, actual)


def test_basic_table_nan_and_zero_cases() -> None:
    """NaNs, all-zero columns, and one-row samples reproduce oracle quirks."""
    index = pd.date_range("2020-01-01", periods=60, freq="B")
    series = _returns(60, start="2020-01-01", seed=61)
    with_nans = series.copy()
    with_nans.iloc[[2, 7, 20]] = np.nan
    cases = [
        (with_nans, None),
        (pd.Series(0.0, index=index), None),
        (pd.Series([0.01], index=index[:1]), None),
        (pd.Series([-0.01, 0.02], index=index[:2]), None),
        (series, with_nans),
    ]
    for returns, benchmark in cases:
        expected = upstream.reports.metrics(returns, benchmark=benchmark, display=False)
        actual = adapter.stats.metrics_table(returns, benchmark=benchmark)
        _assert_table(expected, actual)


def test_basic_table_match_dates_false() -> None:
    """Disabling date matching preserves NaNs as zero-filled rows."""
    returns = _returns(120, seed=71)
    returns.iloc[[3, 9]] = np.nan
    benchmark = _returns(120, seed=72, drift=0.0002, scale=0.009)
    expected = upstream.reports.metrics(
        returns, benchmark=benchmark, display=False, match_dates=False
    )
    actual = adapter.stats.metrics_table(returns, benchmark=benchmark, match_dates=False)
    _assert_table(expected, actual)


def _assert_table_typed(expected: pd.DataFrame, actual: pd.DataFrame) -> None:
    """Compare a full table cell by cell, including exact Python types."""
    _assert_table(expected, actual)
    for row in expected.index:
        for column in expected.columns:
            left = expected.loc[row, column]
            right = actual.loc[row, column]
            assert type(right) is type(left), (row, column, type(left), type(right))


@pytest.mark.parametrize("periods", [60, 250, 500])
@pytest.mark.parametrize("rf", [0.0, 0.025])
@pytest.mark.parametrize("with_benchmark", [False, True])
def test_full_table_parity(periods: int, rf: float, with_benchmark: bool) -> None:
    """The full table matches the oracle across lengths, rates, and benchmarks."""
    returns = _returns(periods, seed=81)
    benchmark = _returns(periods, seed=82, drift=0.0002, scale=0.009) if with_benchmark else None
    expected = upstream.reports.metrics(
        returns, benchmark=benchmark, rf=rf, display=False, mode="full"
    )
    actual = adapter.stats.metrics_table(returns, benchmark=benchmark, rf=rf, mode="full")
    _assert_table_typed(expected, actual)
    assert len(actual) == (81 if with_benchmark else 75)


def test_full_table_monthly_and_titles() -> None:
    """Monthly input, custom titles, and a benchmark frame match the oracle."""
    monthly = _returns(72, freq="ME", start="2018-01-31", drift=0.004, scale=0.03)
    benchmark = pd.DataFrame(
        {"bench": _returns(72, freq="ME", start="2018-01-31", seed=41, drift=0.002, scale=0.02)}
    )
    expected = upstream.reports.metrics(
        monthly,
        benchmark=benchmark,
        rf=0.02,
        display=False,
        mode="full",
        periods_per_year=12,
        strategy_title="Mine",
        benchmark_title="Market",
    )
    actual = adapter.stats.metrics_table(
        monthly,
        benchmark=benchmark,
        rf=0.02,
        mode="full",
        periods_per_year=12,
        strategy_title="Mine",
        benchmark_title="Market",
    )
    _assert_table_typed(expected, actual)
    assert list(actual.columns) == ["Market", "Mine"]


def test_full_table_compounded_false() -> None:
    """The non-compounded full table renames the cumulative row and matches."""
    returns = _returns(240, seed=86)
    benchmark = _returns(240, seed=87, drift=0.0002, scale=0.009)
    expected = upstream.reports.metrics(
        returns, benchmark=benchmark, display=False, mode="full", compounded=False
    )
    actual = adapter.stats.metrics_table(
        returns, benchmark=benchmark, mode="full", compounded=False
    )
    _assert_table_typed(expected, actual)
    assert "Total Return" in actual.index


def test_full_table_nan_and_zero_cases() -> None:
    """NaNs, all-zero columns, and one- or two-row samples match the oracle."""
    index = pd.date_range("2020-01-01", periods=60, freq="B")
    series = _returns(60, start="2020-01-01", seed=91)
    with_nans = series.copy()
    with_nans.iloc[[2, 7, 20]] = np.nan
    cases = [
        (with_nans, None),
        (pd.Series(0.0, index=index), None),
        (pd.Series([0.01], index=index[:1]), None),
        (pd.Series([-0.01, 0.02], index=index[:2]), None),
        (series, with_nans),
    ]
    for returns, benchmark in cases:
        expected = upstream.reports.metrics(
            returns, benchmark=benchmark, display=False, mode="full"
        )
        actual = adapter.stats.metrics_table(returns, benchmark=benchmark, mode="full")
        _assert_table_typed(expected, actual)


def test_full_table_large_total_keeps_comma_string() -> None:
    """A thousands-separated total survives as a string, matching the oracle."""
    index = pd.date_range("2021-01-01", periods=3, freq="B")
    returns = pd.Series([-600.0, 800.0, 900.0], index=index)
    expected = upstream.reports.metrics(returns, display=False, mode="full", compounded=False)
    actual = adapter.stats.metrics_table(returns, mode="full", compounded=False)
    _assert_table_typed(expected, actual)
    assert actual.loc["Total Return", "Strategy"] == "1,100.00"


def test_full_table_zero_benchmark_greek_quirks() -> None:
    """A constant benchmark yields zero Greeks and blank correlations."""
    rng = np.random.default_rng(111)
    index = pd.date_range("2020-01-01", periods=60, freq="B")
    returns = pd.Series(np.abs(rng.normal(0.001, 0.002, 60)), index=index)
    benchmark = pd.Series(0.0, index=index)
    expected = upstream.reports.metrics(returns, benchmark=benchmark, display=False, mode="full")
    actual = adapter.stats.metrics_table(returns, benchmark=benchmark, mode="full")
    _assert_table_typed(expected, actual)
    assert actual.loc["Beta", "Strategy"] == "0.0"
    assert actual.loc["Alpha", "Strategy"] == "0.0"
    assert actual.loc["Correlation", "Strategy"] == "-"


def test_full_table_rf_series() -> None:
    """A time-varying risk-free rate matches the oracle, including its quirks."""
    returns = _returns(250, seed=101)
    rf = pd.Series(np.linspace(0.01, 0.04, 250), index=returns.index)
    expected = upstream.reports.metrics(returns, rf=rf, display=False, mode="full")
    actual = adapter.stats.metrics_table(returns, rf=rf, mode="full")
    _assert_table_typed(expected, actual)
    assert actual.loc["Ulcer Performance Index", "Strategy"] == "-"
    assert actual.loc["Serenity Index", "Strategy"] == "-"


def test_table_rejects_unknown_mode_and_display() -> None:
    """Unknown table modes and display output fail explicitly."""
    returns = _returns(60)
    bad_mode: Any = "daily"
    with pytest.raises(NotImplementedError, match="unsupported"):
        adapter.stats.metrics_table(returns, mode=bad_mode)
    with pytest.raises(NotImplementedError, match="display"):
        adapter.stats.metrics_table(returns, display=True)
