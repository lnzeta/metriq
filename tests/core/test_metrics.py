"""Scalar metric tests with exact expected values."""

from __future__ import annotations

from statistics import NormalDist
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from metriq.core.metrics import (
    CagrBasis,
    CvarMethod,
    DispersionPolicy,
    WinRateDenominator,
    ZeroRisk,
    anchored_cagr,
    avg_down_return,
    avg_up_return,
    best,
    cagr,
    calmar,
    conditional_value_at_risk,
    kurtosis,
    mean_return,
    positive_share,
    profit_factor,
    sharpe,
    skew,
    sortino,
    total_return,
    twelve_month_win_rate,
    value_at_risk,
    volatility,
    win_rate,
    win_year_rate,
    worst,
)

if TYPE_CHECKING:
    from metriq.core.types import Kind

pytestmark = pytest.mark.unit

RETURNS = np.array([0.10, -0.05, 0.02, 0.03])
DATES = np.array(["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-28"], dtype="datetime64[D]")


def test_total_return_prices_and_returns() -> None:
    """Total return uses endpoint growth for prices and comp for returns."""
    prices = np.array([100.0, 110.0, 99.0, 120.0])
    assert total_return(prices) == pytest.approx(0.20)
    expected = 1.10 * 0.95 * 1.02 * 1.03 - 1.0
    assert total_return(RETURNS, kind="returns") == pytest.approx(expected)
    assert total_return(RETURNS, kind="returns", compounded=False) == pytest.approx(0.10)
    assert np.isnan(total_return([np.nan]))
    assert np.isnan(total_return([100.0]))
    assert np.isnan(total_return([np.nan, np.nan], kind="returns"))


def test_cagr_prices() -> None:
    """CAGR annualizes endpoint growth over calendar days or periods."""
    dates = np.array(["2022-01-01", "2023-01-01", "2024-01-01"], dtype="datetime64[D]")
    prices = np.array([100.0, 110.0, 121.0])
    years = 730 / 365.25
    assert cagr(prices, dates) == pytest.approx(1.21 ** (1 / years) - 1)
    assert cagr(prices, dates, basis="periods", annualization=2) == pytest.approx(0.21)
    assert cagr(prices, dates, basis="periods", annualization=1) == pytest.approx(0.10)


def test_cagr_returns() -> None:
    """Returns CAGR compounds observed returns with an explicit basis."""
    dates = np.array(["2023-01-01", "2024-01-01"], dtype="datetime64[D]")
    returns = np.array([0.10, 0.10])
    years = 365 / 365.25
    assert cagr(returns, dates, kind="returns") == pytest.approx(1.21 ** (1 / years) - 1)
    assert cagr(returns, dates, kind="returns", basis="periods", annualization=2) == pytest.approx(
        0.21
    )


def test_cagr_edge_cases() -> None:
    """Undefined growth, missing dates, and invalid options are handled."""
    dates = np.array(["2022-01-01", "2024-01-01"], dtype="datetime64[D]")
    assert np.isnan(cagr([np.nan], dates[:1]))
    assert np.isnan(cagr([100.0], dates[:1]))
    assert np.isnan(cagr([0.0, 100.0], dates))
    assert cagr(
        [0.0, -1.0], dates, kind="returns", basis="periods", annualization=2
    ) == pytest.approx(-1.0)
    assert np.isnan(cagr([-0.5, -1.5], dates, kind="returns", basis="periods", annualization=2))
    assert np.isnan(cagr([0.1], dates[:1], kind="returns"))
    with pytest.raises(ValueError, match="dates are required"):
        cagr([100.0, 110.0])
    with pytest.raises(ValueError, match="basis must be"):
        cagr([100.0, 110.0], dates, basis=cast("CagrBasis", "other"))
    with pytest.raises(ValueError, match="kind must be"):
        cagr([100.0, 110.0], dates, kind=cast("Kind", "other"))
    with pytest.raises(ValueError, match="annualization"):
        cagr([100.0, 110.0], dates, basis="periods", annualization=0)


def test_mean_and_volatility() -> None:
    """Mean and volatility annualize explicitly."""
    returns = np.array([0.01, 0.02, -0.01])
    assert mean_return(returns, annualization=12) == pytest.approx(returns.mean() * 12)
    assert mean_return(returns, annualization=12, annualize=False) == pytest.approx(returns.mean())
    assert volatility(returns, annualization=12) == pytest.approx(returns.std(ddof=1) * np.sqrt(12))
    assert volatility(returns, annualization=12, annualize=False) == pytest.approx(
        returns.std(ddof=1)
    )
    assert np.isnan(mean_return([np.nan]))
    assert np.isnan(volatility([0.01]))
    with pytest.raises(ValueError, match="annualization"):
        mean_return(returns, annualization=0)
    with pytest.raises(ValueError, match="annualization"):
        volatility(returns, annualization=-1)


def test_sharpe_scalar_rf() -> None:
    """The annualized scalar rate is deannualized before Sharpe."""
    returns = np.array([0.01, 0.02, 0.03])
    rate = 1.12 ** (1 / 12) - 1
    excess = returns - rate
    expected = excess.mean() / excess.std(ddof=1) * np.sqrt(12)
    assert sharpe(returns, 0.12, annualization=12) == pytest.approx(expected)
    expected_unannualized = excess.mean() / excess.std(ddof=1)
    assert sharpe(returns, 0.12, annualization=12, annualize=False) == pytest.approx(
        expected_unannualized
    )


def test_sharpe_series_rf_and_first_return_quirk() -> None:
    """A per-period rate series aligns positionally; the first excess return can drop."""
    returns = np.array([0.01, 0.02, 0.03])
    rf = np.array([0.001, 0.001, 0.001])
    excess = returns - rf
    expected = excess.mean() / excess.std(ddof=1) * np.sqrt(252)
    assert sharpe(returns, rf) == pytest.approx(expected)
    dropped = np.array([np.nan, 0.02 - 0.001, 0.03 - 0.001])
    expected_dropped = dropped[1:].mean() / dropped[1:].std(ddof=1) * np.sqrt(252)
    assert sharpe(returns, rf, drop_first_excess=True) == pytest.approx(expected_dropped)


def test_sharpe_zero_risk_policies() -> None:
    """Zero dispersion yields NaN or infinity explicitly."""
    constant = np.array([0.01, 0.01, 0.01])
    assert np.isnan(sharpe(constant))
    assert sharpe(constant, zero_risk="inf") == float("inf")
    assert np.isnan(sharpe([np.nan, np.nan]))
    assert np.isnan(sharpe([0.01]))
    with pytest.raises(ValueError, match="zero_risk must be"):
        sharpe(constant, zero_risk=cast("ZeroRisk", "other"))


def test_sortino() -> None:
    """Sortino uses downside deviation over all observed excess returns."""
    returns = np.array([0.02, -0.01, 0.03, -0.02])
    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    expected = returns.mean() / downside * np.sqrt(12)
    assert sortino(returns, annualization=12) == pytest.approx(expected)
    assert sortino(returns, annualization=12, annualize=False) == pytest.approx(
        returns.mean() / downside
    )
    assert np.isnan(sortino([np.nan]))
    with pytest.raises(ValueError, match="zero_risk must be"):
        sortino(returns, zero_risk=cast("ZeroRisk", "other"))


def test_sortino_zero_downside() -> None:
    """All-positive excess returns leave downside deviation at zero."""
    returns = np.array([0.01, 0.02])
    assert np.isnan(sortino(returns))
    assert sortino(returns, zero_risk="inf") == float("inf")


def test_calmar_prices() -> None:
    """Calmar divides CAGR by the absolute maximum drawdown."""
    prices = np.array([100.0, 80.0, 120.0])
    dates = np.array(["2022-01-01", "2023-01-01", "2024-01-01"], dtype="datetime64[D]")
    years = 730 / 365.25
    expected_cagr = 1.2 ** (1 / years) - 1
    assert calmar(prices, dates) == pytest.approx(expected_cagr / 0.2)
    assert calmar([100.0, 110.0], dates[:2]) == float("inf")
    assert np.isnan(calmar([100.0, 100.0], dates[:2]))


def test_calmar_uses_explicit_baseline() -> None:
    """Returns input uses the known 1.0 baseline when requested."""
    returns = np.array([-0.2, 0.5])
    result = calmar(
        returns,
        dates=np.array(["2023-01-01", "2024-01-01"], dtype="datetime64[D]"),
        kind="returns",
        cagr_basis="periods",
        annualization=2,
        drawdown_baseline="explicit",
    )
    assert result == pytest.approx(1.0)
    assert np.isnan(
        calmar(
            np.array([-2.0]),
            dates=np.array(["2023-01-01"], dtype="datetime64[D]"),
            kind="returns",
            cagr_basis="periods",
            annualization=1,
            drawdown_baseline="explicit",
        )
    )


def test_skew_and_kurtosis_match_pandas() -> None:
    """Skew and excess kurtosis use the adjusted Fisher-Pearson formulas."""
    assert skew([1, 2, 4, 8]) == pytest.approx(1.1376243669576889)
    assert kurtosis([1, 2, 4, 8]) == pytest.approx(0.7576559546313781)
    assert skew([1, 2, 3, 4]) == pytest.approx(0.0)
    assert kurtosis([1, 2, 3, 4]) == pytest.approx(-1.200000000000001)
    assert np.isnan(skew([1, 2]))
    assert np.isnan(kurtosis([1, 2, 3]))
    assert np.isnan(skew([1, 1, 1]))
    assert np.isnan(kurtosis([1, 1, 1, 1]))
    assert skew([np.nan, 1, 2, 4, 8]) == pytest.approx(1.1376243669576889)
    assert kurtosis([np.nan, 1, 2, 4, 8]) == pytest.approx(0.7576559546313781)
    assert np.isnan(skew([]))


def test_best_worst_and_period_aggregation() -> None:
    """Best/worst can aggregate within calendar periods."""
    returns = np.array([0.10, -0.20, 0.05])
    dates = np.array(["2024-01-02", "2024-01-31", "2024-02-29"], dtype="datetime64[D]")
    assert best(returns) == pytest.approx(0.10)
    assert worst(returns) == pytest.approx(-0.20)
    assert best(returns, dates, freq="month") == pytest.approx(0.05)
    assert worst(returns, dates, freq="month") == pytest.approx(1.10 * 0.80 - 1.0)
    assert np.isnan(best([np.nan]))
    assert np.isnan(worst([np.nan]))
    with pytest.raises(ValueError, match="dates are required"):
        best(returns, freq="month")


def test_win_rate_raw_and_aggregated() -> None:
    """Win rate counts positive outcomes among non-zero observations."""
    returns = np.array([0.10, -0.10, 0.0, 0.20])
    assert win_rate(returns) == pytest.approx(2 / 3)
    dates = np.array(
        ["2024-01-02", "2024-01-31", "2024-02-01", "2024-02-29"], dtype="datetime64[D]"
    )
    assert win_rate(returns, dates, freq="month") == pytest.approx(1 / 2)
    assert win_rate([0.0, 0.0]) == 0.0
    assert np.isnan(win_rate([np.nan]))


def test_profit_factor() -> None:
    """Profit factor divides gross wins by gross losses."""
    assert profit_factor([0.10, -0.05, 0.20, 0.0]) == pytest.approx(6.0)
    assert profit_factor([0.10, 0.20]) == float("inf")
    assert profit_factor([0.0, 0.0]) == 0.0
    assert profit_factor([np.nan]) == 0.0


def test_value_at_risk() -> None:
    """Normal VaR uses the sample mean and standard deviation."""
    returns = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    expected = NormalDist().inv_cdf(0.05) * returns.std(ddof=1)
    assert value_at_risk(returns) == pytest.approx(expected)
    assert value_at_risk(returns, confidence=95) == pytest.approx(expected)
    assert value_at_risk(returns, sigma=2) == pytest.approx(2 * expected)
    assert np.isnan(value_at_risk([0.01]))
    with pytest.raises(ValueError, match="confidence"):
        value_at_risk(returns, confidence=150)


def test_conditional_value_at_risk_normal_and_historical() -> None:
    """CVaR supports Gaussian and empirical tail estimators."""
    returns = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    expected_normal = -0.03261435315261966
    assert conditional_value_at_risk(returns) == pytest.approx(expected_normal)
    assert conditional_value_at_risk(returns, method="historical") == pytest.approx(-0.02)
    assert conditional_value_at_risk([0.01]) == pytest.approx(0.01)
    assert conditional_value_at_risk(returns, sigma=0) == pytest.approx(returns.mean())
    assert np.isnan(conditional_value_at_risk([np.nan]))
    with pytest.raises(ValueError, match="method must be"):
        conditional_value_at_risk(returns, method=cast("CvarMethod", "other"))
    with pytest.raises(ValueError, match="confidence"):
        conditional_value_at_risk(returns, confidence=-1)


def test_average_up_and_down_returns() -> None:
    """Up means are positive; down means include zeros."""
    returns = np.array([0.10, -0.10, 0.0])
    assert avg_up_return(returns) == pytest.approx(0.10)
    assert avg_down_return(returns) == pytest.approx(-0.05)
    assert np.isnan(avg_up_return([-0.1]))
    assert np.isnan(avg_down_return([0.1]))


def test_win_year_rate() -> None:
    """Yearly win rates count positive years and can drop the first year."""
    returns = np.array([0.10, -0.20, 0.30])
    assert win_year_rate(returns) == pytest.approx(2 / 3)
    assert win_year_rate(returns, exclude_first=True) == pytest.approx(1 / 2)
    assert np.isnan(win_year_rate([]))
    assert np.isnan(win_year_rate([np.nan]))
    assert np.isnan(win_year_rate([0.1], exclude_first=True))
    assert win_year_rate([np.nan, 0.1, -0.2], exclude_first=True) == pytest.approx(0.5)


def test_twelve_month_win_rate() -> None:
    """Twelve-month windows compare price levels twelve month ends apart."""
    dates = (np.arange("2022-01-31", "2023-03-31", dtype="datetime64[M]")).astype("datetime64[ns]")
    rising = 100.0 + np.arange(dates.size, dtype=np.float64)
    assert twelve_month_win_rate(rising, dates) == pytest.approx(1.0)
    falling = np.array(rising, copy=True)
    falling[-1] = 1.0
    assert twelve_month_win_rate(falling, dates) == pytest.approx(0.5)
    assert np.isnan(twelve_month_win_rate(rising[:5], dates[:5]))


def test_positive_share_and_denominators() -> None:
    """Positive shares use the all-position denominator."""
    values = np.array([np.nan, 0.1, -0.2, 0.0, 0.3])
    assert positive_share(values) == pytest.approx(2 / 5)
    assert positive_share(values, exclude_first=True) == pytest.approx(1 / 2)
    assert np.isnan(positive_share(np.array([])))
    assert positive_share(np.array([np.nan])) == 0.0
    yearly = np.array([np.nan, 0.1, np.nan, -0.2])
    assert win_year_rate(yearly, exclude_first=True, denominator="all") == pytest.approx(1 / 3)
    assert win_year_rate(yearly, exclude_first=True) == pytest.approx(0.5)
    assert np.isnan(win_year_rate(np.array([np.nan, np.nan]), exclude_first=True))
    with pytest.raises(ValueError, match="denominator"):
        win_year_rate(yearly, denominator=cast("WinRateDenominator", "other"))


def test_sharpe_range_dispersion_and_validation() -> None:
    """The range policy rejects flat excess returns."""
    flat = np.full(5, 0.01)
    assert np.isnan(sharpe(flat, dispersion="range"))
    assert sharpe(flat * np.array([1, 1, 1, 1, 1])) != sharpe(flat, dispersion="range")
    varied = np.array([0.01, 0.02, 0.0, 0.03, -0.01])
    assert np.isfinite(sharpe(varied, dispersion="range"))
    with pytest.raises(ValueError, match="dispersion"):
        sharpe(varied, dispersion=cast("DispersionPolicy", "other"))


def test_anchored_cagr_lookback() -> None:
    """Anchored CAGR uses the first date at or after the calendar anchor."""
    dates = np.array(
        ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"], dtype="datetime64[D]"
    )
    prices = np.array([100.0, 110.0, 121.0, 133.1])
    expected = cagr(prices[1:], dates[1:])
    assert anchored_cagr(prices, dates, 2) == pytest.approx(expected)
    assert np.isnan(anchored_cagr(prices[:2], dates[:2], 2))
    assert np.isnan(anchored_cagr([100.0], dates[:1], 1))
    with pytest.raises(ValueError, match="years"):
        anchored_cagr(prices, dates, 0)


def test_anchored_cagr_all_missing() -> None:
    """An all-missing price sample has no anchored CAGR."""
    dates = np.array(["2020-01-01", "2021-01-01"], dtype="datetime64[D]")
    assert np.isnan(anchored_cagr([np.nan, np.nan], dates, 1))
