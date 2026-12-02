"""Property-based invariants for the core engine."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from metriq.core.batch import batch_metrics
from metriq.core.dates import year_fraction
from metriq.core.drawdown import drawdown_episodes, drawdown_series, max_drawdown
from metriq.core.metrics import (
    best,
    cagr,
    calmar,
    consecutive_losses,
    consecutive_wins,
    expected_return,
    kurtosis,
    mean_return,
    profit_factor,
    r_squared,
    sharpe,
    skew,
    sortino,
    total_return,
    volatility,
    win_rate,
    worst,
)
from metriq.core.periods import grouped_returns, monthly_returns, yearly_returns
from metriq.core.returns import comp, log_returns, simple_returns, to_prices

pytestmark = pytest.mark.property

_SETTINGS = settings(deadline=None, max_examples=30)


@st.composite
def _returns(draw: st.DrawFn, *, min_size: int = 2, max_size: int = 40) -> np.ndarray:
    """Generate a return vector with possible interior gaps."""
    values = draw(
        arrays(
            np.float64,
            draw(st.integers(min_value=min_size, max_value=max_size)),
            elements=st.floats(
                min_value=-0.9,
                max_value=0.5,
                allow_nan=False,
                allow_infinity=False,
                width=64,
            ),
        )
    )
    gaps = draw(
        st.lists(
            st.integers(min_value=0, max_value=values.size - 1),
            max_size=max(1, values.size // 4),
        )
    )
    if gaps:
        values[np.asarray(gaps)] = np.nan
    if np.isnan(values).all():
        values[0] = 0.01
    return values


def _dates(size: int) -> np.ndarray:
    """Return consecutive datetime64[ns] dates."""
    return (np.datetime64("2020-01-01", "D") + np.arange(size)).astype("datetime64[ns]")


@_SETTINGS
@given(_returns())
def test_simple_returns_reconstruct_from_prices(returns: np.ndarray) -> None:
    """Prices rebuilt with a baseline recover every observed simple return."""
    prices = to_prices(returns, start=100.0, prepend_baseline=True)
    recovered = simple_returns(prices)[1:]
    observed = ~np.isnan(returns)
    assert observed.any()
    np.testing.assert_allclose(recovered[observed], returns[observed], rtol=1e-10, atol=1e-12)


@_SETTINGS
@given(_returns())
def test_log_returns_reconstruct_from_prices(returns: np.ndarray) -> None:
    """Prices rebuilt from log returns recover every observed log return."""
    prices = to_prices(returns, kind="log", start=100.0, prepend_baseline=True)
    recovered = log_returns(prices)[1:]
    observed = ~np.isnan(returns)
    np.testing.assert_allclose(recovered[observed], returns[observed], rtol=1e-9, atol=1e-12)


@_SETTINGS
@given(_returns())
def test_comp_matches_price_path(returns: np.ndarray) -> None:
    """Skipped compounding equals terminal growth of the filled price path."""
    prices = to_prices(returns, start=100.0)
    assert prices[-1] / 100.0 - 1.0 == pytest.approx(comp(returns, nan_policy="zero"))


@_SETTINGS
@given(_returns(min_size=2, max_size=80), st.integers(min_value=0, max_value=3))
def test_drawdown_never_positive(returns: np.ndarray, policy_index: int) -> None:
    """Both baseline policies produce non-positive drawdowns."""
    prices = to_prices(np.nan_to_num(returns, nan=0.0), start=100.0)
    policy = ("running_max", "explicit")[policy_index % 2]
    result = drawdown_series(prices, baseline=policy, from_returns=policy_index == 3)
    observed = result[~np.isnan(result)]
    assert np.all(observed <= 0.0)


@_SETTINGS
@given(_returns(min_size=2, max_size=40))
def test_drawdown_episode_invariants(returns: np.ndarray) -> None:
    """Episodes have ordered boundaries, a valley inside, and negative depth."""
    prices = to_prices(np.nan_to_num(returns, nan=0.0), start=100.0)
    dates = _dates(prices.size)
    series = drawdown_series(prices)
    for policy in ("recovery", "underwater"):
        episodes = drawdown_episodes(series, dates, policy=policy, include_clean_depth=True)
        assert np.all(episodes.start_indices <= episodes.valley_indices)
        assert np.all(episodes.valley_indices <= episodes.end_indices)
        assert np.all(episodes.depth <= 0.0)
        assert np.all(episodes.length_days >= 0)
        assert episodes.clean_depth is not None
        assert episodes.clean_depth.size == len(episodes)


@_SETTINGS
@given(_returns(min_size=6, max_size=40))
def test_grouped_returns_preserve_total_return(returns: np.ndarray) -> None:
    """Monthly and yearly compounding agree with daily compounding."""
    dates = _dates(returns.size)
    expected = comp(returns, nan_policy="zero")
    assert comp(monthly_returns(returns, dates).values, nan_policy="zero") == pytest.approx(
        expected
    )
    assert comp(yearly_returns(returns, dates).values, nan_policy="zero") == pytest.approx(expected)
    quarterly = grouped_returns(returns, dates, "quarter").values
    assert comp(quarterly, nan_policy="zero") == pytest.approx(expected)


@_SETTINGS
@given(_returns(min_size=6, max_size=40))
def test_grouped_sums_preserve_total_sum(returns: np.ndarray) -> None:
    """Summed period returns add up to the summed daily returns."""
    dates = _dates(returns.size)
    expected = np.nansum(returns)
    assert np.nansum(monthly_returns(returns, dates, compounded=False).values) == pytest.approx(
        expected
    )
    assert np.nansum(yearly_returns(returns, dates, compounded=False).values) == pytest.approx(
        expected
    )


@_SETTINGS
@given(_returns())
def test_batch_matches_single_series(returns: np.ndarray) -> None:
    """Every batch field equals the corresponding single-row metric."""
    matrix = np.vstack((returns, -returns / 2.0))
    dates = _dates(matrix.shape[1])
    result = batch_metrics(matrix, dates, kind="returns")
    fields = (
        "total_return",
        "cagr",
        "mean",
        "volatility",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "best",
        "worst",
        "win_rate",
        "profit_factor",
        "skew",
        "kurtosis",
    )
    for row in range(matrix.shape[0]):
        series = matrix[row]
        prices = np.cumprod(np.where(np.isnan(series), 1.0, 1.0 + series))
        expected = {
            "total_return": total_return(series, kind="returns"),
            "cagr": cagr(series, dates, kind="returns"),
            "mean": mean_return(series),
            "volatility": volatility(series),
            "sharpe": sharpe(series),
            "sortino": sortino(series),
            "max_drawdown": max_drawdown(prices),
            "calmar": calmar(series, dates, kind="returns"),
            "best": best(series),
            "worst": worst(series),
            "win_rate": win_rate(series),
            "profit_factor": profit_factor(series),
            "skew": skew(series),
            "kurtosis": kurtosis(series),
        }
        for field in fields:
            np.testing.assert_allclose(
                getattr(result, field)[row],
                expected[field],
                equal_nan=True,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"{field} row {row}",
            )


@_SETTINGS
@given(_returns())
def test_year_fraction_is_non_negative(returns: np.ndarray) -> None:
    """Year fractions equal the elapsed days over 365.25."""
    start = np.datetime64("2020-01-01", "D")
    end = start + np.timedelta64(returns.size, "D")
    assert year_fraction(start, end) == pytest.approx(returns.size / 365.25)


@_SETTINGS
@given(_returns(min_size=2))
def test_expected_return_between_extremes(returns: np.ndarray) -> None:
    """The geometric mean return lies between the observed extremes."""
    observed = returns[~np.isnan(returns)]
    value = expected_return(returns)
    assert observed.min() - 1e-12 <= value <= observed.max() + 1e-12


@_SETTINGS
@given(_returns(min_size=2))
def test_consecutive_runs_are_bounded(returns: np.ndarray) -> None:
    """Streak lengths cannot exceed the sample or each other's complement."""
    observed = returns[~np.isnan(returns)]
    wins = consecutive_wins(observed)
    losses = consecutive_losses(observed)
    assert 0 <= wins <= observed.size
    assert 0 <= losses <= observed.size
    assert wins + losses <= observed.size


@_SETTINGS
@given(_returns(min_size=20, max_size=20), _returns(min_size=20, max_size=20))
def test_r_squared_is_a_probability(returns: np.ndarray, benchmark: np.ndarray) -> None:
    """A defined R-squared lies in [0, 1]."""
    value = r_squared(returns, benchmark)
    if not np.isnan(value):
        assert 0.0 <= value <= 1.0
