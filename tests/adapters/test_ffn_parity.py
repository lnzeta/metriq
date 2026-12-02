"""Golden parity tests against installed ffn 1.4.1."""

from __future__ import annotations

from typing import cast

import ffn as upstream
import numpy as np
import pandas as pd
import pytest

from metriq.adapters import ffn as adapter

pytestmark = [
    pytest.mark.golden,
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore::pandas.errors.Pandas4Warning"),
]


def _nav(
    n_obs: int = 800,
    *,
    start: str = "2018-01-02",
    freq: str = "D",
    seed: int = 7,
    drift: float = 0.0004,
    scale: float = 0.01,
    name: str = "NAV",
    base: float = 100.0,
) -> pd.Series:
    """Build a deterministic synthetic NAV series."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n_obs, freq=freq)
    returns = rng.normal(drift, scale, n_obs)
    return pd.Series(base * np.cumprod(1.0 + returns), index=index, name=name)


def _assert_stats(left: upstream.PerformanceStats, right: adapter.PerformanceStats) -> None:
    """Compare every statistic, its order, and its container."""
    assert isinstance(right.stats, pd.Series)
    assert len(left.stats) == len(right.stats)
    expected_length = 46 if isinstance(right.rf, (float, np.floating)) else 45
    assert len(right.stats) == expected_length
    assert left.stats.index.tolist() == right.stats.index.tolist()
    assert right.stats.name is None
    for key in left.stats.index:
        expected = left.stats[key]
        actual = right.stats[key]
        if isinstance(expected, (pd.Timestamp, np.datetime64, str)):
            assert actual == expected
        else:
            assert np.isclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True), key


def _assert_series(*, exact: bool, left: pd.Series, right: pd.Series) -> None:
    """Compare two price or return Series including labels and frequency."""
    pd.testing.assert_series_equal(left, right, check_exact=exact, check_freq=True)


def _assert_performance(left: upstream.PerformanceStats, right: adapter.PerformanceStats) -> None:
    """Compare the full legacy PerformanceStats surface."""
    assert left.name == right.name
    assert left.start == right.start
    assert left.end == right.end
    assert left.annualization_factor == right.annualization_factor
    _assert_stats(left, right)
    for attribute in (
        "prices",
        "daily_prices",
        "monthly_prices",
        "yearly_prices",
        "returns",
        "log_returns",
        "monthly_returns",
        "yearly_returns",
        "drawdown",
    ):
        expected = getattr(left, attribute, None)
        actual = getattr(right, attribute, None)
        if isinstance(expected, pd.Series):
            _assert_series(exact=True, left=expected, right=cast("pd.Series", actual))
        else:
            is_missing = isinstance(actual, float) and np.isnan(actual)
            assert is_missing
    pd.testing.assert_series_equal(
        left.lookback_returns,
        right.lookback_returns,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
    )
    pd.testing.assert_frame_equal(
        cast("pd.DataFrame", left.return_table),
        right.return_table,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
    )
    if left.drawdown_details is None:
        assert right.drawdown_details is None
    else:
        pd.testing.assert_frame_equal(
            cast("pd.DataFrame", left.drawdown_details),
            cast("pd.DataFrame", right.drawdown_details),
            check_exact=True,
        )
    assert left.to_csv() == right.to_csv()


@pytest.mark.parametrize(
    ("n_obs", "freq"),
    [
        (2, "D"),
        (5, "D"),
        (120, "D"),
        (800, "D"),
        (2000, "D"),
        (600, "B"),
        (260, "W"),
        (72, "ME"),
        (14, "YE"),
    ],
)
def test_performance_parity(n_obs: int, freq: str) -> None:
    """All statistics and containers match ffn across frequencies."""
    prices = _nav(n_obs, freq=freq)
    _assert_performance(upstream.PerformanceStats(prices), adapter.PerformanceStats(prices))


def test_performance_parity_with_missing_observations() -> None:
    """Interior missing prices follow ffn's resample-and-drop behavior."""
    prices = _nav(700)
    values = prices.to_numpy(dtype=float, copy=True)
    values[::37] = np.nan
    prices = pd.Series(values, index=prices.index, name="NAV")
    _assert_performance(upstream.PerformanceStats(prices), adapter.PerformanceStats(prices))


def test_performance_parity_monotonic_and_flat() -> None:
    """All-time-high and flat samples match, including missing drawdowns."""
    index = pd.date_range("2020-01-01", periods=300, freq="D")
    rising = pd.Series(np.linspace(100.0, 150.0, 300), index=index, name="rising")
    left = upstream.PerformanceStats(rising)
    right = adapter.PerformanceStats(rising)
    assert left.drawdown_details is None
    _assert_performance(left, right)
    flat = pd.Series(100.0, index=index, name="flat")
    _assert_performance(upstream.PerformanceStats(flat), adapter.PerformanceStats(flat))


def test_performance_parity_scalar_risk_free() -> None:
    """Scalar risk-free rates enter daily, monthly, and yearly ratios."""
    prices = _nav(800)
    _assert_performance(
        upstream.PerformanceStats(prices, rf=0.02), adapter.PerformanceStats(prices, rf=0.02)
    )


def test_performance_parity_risk_free_price_series() -> None:
    """A risk-free price series is converted on the asset's own calendar."""
    prices = _nav(900)
    rng = np.random.default_rng(11)
    rf_returns = rng.normal(0.0001, 0.0002, prices.size)
    rf_prices = pd.Series(100.0 * np.cumprod(1.0 + rf_returns), index=prices.index, name="RF")
    _assert_performance(
        upstream.PerformanceStats(prices, rf=rf_prices),
        adapter.PerformanceStats(prices, rf=rf_prices),
    )


def test_performance_parity_explicit_annualization() -> None:
    """An explicit annualization factor overrides inference."""
    prices = _nav(500)
    _assert_performance(
        upstream.PerformanceStats(prices, annualization_factor=365),
        adapter.PerformanceStats(prices, annualization_factor=365),
    )


def test_calc_perf_stats_and_calc_stats_parity() -> None:
    """Module-level entry points return the same containers."""
    prices = _nav(500)
    _assert_performance(
        upstream.calc_perf_stats(prices, risk_free_rate=0.01),
        adapter.calc_perf_stats(prices, risk_free_rate=0.01),
    )
    _assert_performance(
        upstream.calc_stats(prices, annualization_factor=252),
        cast("adapter.PerformanceStats", adapter.calc_stats(prices, annualization_factor=252)),
    )


def test_group_parity_series_and_frame() -> None:
    """Groups of one and three columns match stats, prices, lookbacks, and CSV."""
    first = _nav(600, seed=1, name="a")
    second = _nav(650, seed=2, name="b")
    third = _nav(700, seed=3, name="c")
    frame = pd.concat([first, second, third], axis=1).dropna()
    for inputs in ((first,), (first, second, third), (frame,)):
        left = (
            upstream.GroupStats(*inputs)
            if not isinstance(inputs[0], pd.DataFrame)
            else upstream.GroupStats(inputs[0])
        )
        right = (
            adapter.GroupStats(*inputs)
            if not isinstance(inputs[0], pd.DataFrame)
            else adapter.GroupStats(inputs[0])
        )
        assert left._names == right._names
        pd.testing.assert_frame_equal(left.prices, right.prices, check_exact=True)
        assert left.stats.index.tolist() == right.stats.index.tolist()
        for column in left.stats.columns:
            for key in left.stats.index:
                expected = left.stats.loc[key, column]
                actual = right.stats.loc[key, column]
                if isinstance(expected, (pd.Timestamp, np.datetime64, str)):
                    assert actual == expected
                else:
                    assert np.isclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True)
        pd.testing.assert_frame_equal(
            left.lookback_returns,
            right.lookback_returns,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )
        assert left.to_csv() == right.to_csv()


def test_group_parity_risk_free_and_dates() -> None:
    """Group risk-free recalculation and date ranges match ffn."""
    first = _nav(700, seed=4, name="a")
    second = _nav(700, seed=5, name="b")
    left = upstream.GroupStats(first, second)
    right = adapter.GroupStats(first, second)
    left.set_riskfree_rate(0.03)
    right.set_riskfree_rate(0.03)
    for key in left.stats.index:
        for column in left.stats.columns:
            expected = left.stats.loc[key, column]
            actual = right.stats.loc[key, column]
            if isinstance(expected, (pd.Timestamp, np.datetime64, str)):
                assert actual == expected
            else:
                assert np.isclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True)
    left.set_date_range("2018-04-01", "2019-04-01")
    right.set_date_range("2018-04-01", "2019-04-01")
    pd.testing.assert_frame_equal(left.prices, right.prices, check_exact=True)
    assert left.to_csv() == right.to_csv()


def test_performance_parity_non_positive_prices() -> None:
    """Legacy statistics accept negative price levels."""
    index = pd.date_range("2020-01-01", periods=8, freq="B")
    prices = pd.Series([10.0, 10.0, 30.0, 31.0, 32.0, 33.0, -100.3, -100.3], index=index, name="S")
    with pytest.warns(RuntimeWarning):
        left = upstream.PerformanceStats(prices)
    _assert_performance(left, adapter.PerformanceStats(prices))


def test_zero_price_recovery_is_accepted() -> None:
    """A zero price followed by a positive price is accepted like upstream."""
    index = pd.date_range("2020-01-01", periods=4, freq="B")
    prices = pd.Series([100.0, 0.0, 0.0, 1.0], index=index, name="S")
    with pytest.warns(RuntimeWarning):
        left = upstream.PerformanceStats(prices)
    right = adapter.PerformanceStats(prices)
    for key in ("total_return", "cagr", "max_drawdown", "calmar"):
        assert np.isclose(right.stats[key], left.stats[key], rtol=1e-10, atol=1e-12), key
    pd.testing.assert_series_equal(right.returns, left.returns, check_exact=True)


def test_zero_price_recovery_across_periods_is_accepted() -> None:
    """A zero block spanning monthly resampling does not reject the sample."""
    index = pd.date_range("2020-01-01", periods=100, freq="B")
    values = np.linspace(100.0, 120.0, 100)
    values[30:40] = 0.0
    values[40:] = np.linspace(1.0, 20.0, 60)
    prices = pd.Series(values, index=index, name="S")
    with pytest.warns(RuntimeWarning):
        left = upstream.PerformanceStats(prices)
    with pytest.warns(RuntimeWarning):
        right = adapter.PerformanceStats(prices)
    for key in ("total_return", "cagr", "max_drawdown", "calmar"):
        assert np.isclose(right.stats[key], left.stats[key], rtol=1e-10, atol=1e-12), key
    pd.testing.assert_frame_equal(
        right.return_table,
        cast("pd.DataFrame", left.return_table),
    )


def test_group_result_subclass() -> None:
    """GroupStats remains usable as the base of a legacy Result class."""

    class Result(adapter.GroupStats):
        pass

    result = Result(_nav(300, name="only"))
    assert isinstance(result, adapter.GroupStats)
    assert isinstance(result["only"], adapter.PerformanceStats)
