"""Tests for the compatibility numeric primitives."""

from __future__ import annotations

from statistics import NormalDist
from typing import Any, cast

import numpy as np
import pytest

from metriq.core.drawdown import auto_drawdown_series
from metriq.core.metrics import (
    adjusted_sortino,
    alpha,
    annualized_total,
    autocorr_penalty,
    avg_loss_return,
    avg_nonzero_return,
    avg_win_return,
    beta,
    burke_ratio,
    cagr,
    cagr_from_total,
    calmar,
    common_sense_ratio,
    consecutive_losses,
    consecutive_wins,
    correlation,
    cpc_index,
    expected_return,
    exposure,
    gain_to_pain_ratio,
    information_ratio,
    kelly_criterion,
    kurtosis,
    omega,
    outlier_loss_ratio,
    outlier_win_ratio,
    pain_index,
    pain_ratio,
    payoff_ratio,
    probabilistic_sharpe_ratio,
    profit_factor,
    profit_ratio,
    r_squared,
    recovery_factor,
    risk_adjusted_return,
    risk_of_ruin,
    risk_return_ratio,
    serenity_index,
    sharpe,
    skew,
    sortino,
    sterling_ratio,
    tail_ratio,
    treynor_ratio,
    ulcer_index,
    ulcer_performance_index,
    value_at_risk,
    win_loss_ratio,
    win_rate,
    window_cagr,
    window_return,
)
from metriq.core.returns import comp, excess_returns

pytestmark = pytest.mark.unit

MONTH_DATES = np.array(
    ["2023-10-31", "2023-11-30", "2023-12-29", "2024-01-31", "2024-02-29"],
    dtype="datetime64[D]",
)
RETURNS = np.array([0.02, -0.01, 0.03, -0.02, 0.01])


def test_annualized_total() -> None:
    """Total returns annualize with an explicit year count."""
    assert annualized_total(0.21, 2.0) == pytest.approx(np.sqrt(1.21) - 1.0)
    assert annualized_total(-1.0, 1.0) == -1.0
    assert np.isnan(annualized_total(-1.5, 1.0))
    assert np.isnan(annualized_total(0.1, 0.0))
    assert np.isnan(annualized_total(float("nan"), 1.0))


def test_cagr_from_total() -> None:
    """A total return annualizes from an explicit observation count."""
    assert cagr_from_total(0.21, 1, 1) == pytest.approx(0.21)
    assert cagr_from_total(0.21, 504, 252) == pytest.approx(np.sqrt(1.21) - 1.0)
    assert np.isnan(cagr_from_total(-1.5, 252, 252))
    with pytest.raises(ValueError, match="periods"):
        cagr_from_total(0.1, 252, 0)


def test_autocorr_penalty() -> None:
    """The penalty is one for short or constant samples and grows with autocorrelation."""
    assert autocorr_penalty([0.01]) == 1.0
    assert autocorr_penalty([0.01, 0.01, 0.01]) == 1.0
    assert autocorr_penalty(np.array([0.1, 0.2, 0.3, 0.4])) == pytest.approx(2.0)
    assert autocorr_penalty(np.array([0.1, -0.1, 0.1, -0.1])) == pytest.approx(2.0)


def test_exposure() -> None:
    """Exposure counts non-zero observations and rounds up to a percent."""
    assert exposure([0.1, 0.0, 0.2, np.nan]) == pytest.approx(0.67)
    assert exposure([0.0, 0.0]) == 0.0
    assert exposure([np.nan]) == 0.0


def test_adjusted_sortino() -> None:
    """The adjusted ratio is the Sortino ratio over sqrt(2)."""
    expected = sortino(RETURNS) / np.sqrt(2.0)
    assert adjusted_sortino(RETURNS) == pytest.approx(expected)
    assert np.isnan(adjusted_sortino([0.01]))


def test_probabilistic_sharpe_ratio() -> None:
    """The probability uses the Sharpe ratio, skew, and raw kurtosis."""
    standard = sharpe(RETURNS, annualize=False, zero_risk="inf")
    skew_value = skew(RETURNS)
    raw_kurtosis = kurtosis(RETURNS) + 3.0
    sigma = np.sqrt(
        (1.0 - skew_value * standard + ((raw_kurtosis - 1.0) / 4.0) * standard**2)
        / (RETURNS.size - 1)
    )
    expected = NormalDist().cdf(standard / sigma)
    assert probabilistic_sharpe_ratio(RETURNS) == pytest.approx(expected)
    assert np.isnan(probabilistic_sharpe_ratio([0.01]))


def test_probabilistic_sharpe_ratio_ignores_nan_count() -> None:
    """Leading NaNs do not inflate PSR: n counts observed returns only.

    Regression: the denominator used the raw array size while
    sharpe/skew/kurtosis dropped NaNs.
    """
    expected = probabilistic_sharpe_ratio(RETURNS)
    with_nans = np.concatenate(([np.nan, np.nan], RETURNS))
    assert probabilistic_sharpe_ratio(with_nans) == pytest.approx(expected)


def test_omega() -> None:
    """Omega sums gains above the threshold over losses below it."""
    values = np.array([0.02, -0.01, 0.03, -0.02])
    assert omega(values) == pytest.approx(0.05 / 0.03)
    annual_rate = 0.025
    daily = (1.0 + annual_rate) ** (1.0 / 252.0) - 1.0
    deviations = values - daily
    expected = deviations[deviations > 0].sum() / -deviations[deviations < 0].sum()
    assert omega(values, rf=annual_rate) == pytest.approx(expected)
    assert np.isnan(omega([0.01]))
    assert np.isnan(omega(values, required_return=-1.0))
    assert np.isnan(omega([0.01, 0.02]))


def test_pain_family_uses_explicit_baseline() -> None:
    """Pain ratios share pain_index's explicit-baseline drawdown series.

    Regression: pain_ratio/sterling/burke used the running-max baseline on
    rebuilt wealth (first-period loss invisible) while pain_index used the
    explicit baseline, so the Pain Ratio denominator was not the Pain Index.
    """
    values = np.array([-0.05, 0.10, -0.20, 0.05])
    dates = np.array(
        ["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-30"], dtype="datetime64[D]"
    )
    growth = cagr(values, dates, kind="returns", basis="periods", annualization=252)
    assert pain_ratio(
        values, dates, kind="returns", cagr_basis="periods", annualization=252
    ) == pytest.approx(growth / pain_index(values))
    drawdown = auto_drawdown_series(values)
    assert burke_ratio(
        values, dates, kind="returns", cagr_basis="periods", annualization=252
    ) == pytest.approx(growth / float(np.sqrt(np.mean(drawdown**2))))
    # Explicit troughs are -0.20 and -0.05: mean of the deepest 3, plus 0.1.
    assert sterling_ratio(
        values, dates, kind="returns", cagr_basis="periods", annualization=252
    ) == pytest.approx(growth / 0.225)
    # The legacy running-max baseline remains available on request and differs.
    legacy = pain_ratio(
        values,
        dates,
        kind="returns",
        cagr_basis="periods",
        annualization=252,
        drawdown_baseline="running_max",
    )
    assert legacy != pytest.approx(growth / pain_index(values))


def test_gain_to_pain_ratio() -> None:
    """Gain-to-pain divides summed gains by absolute summed losses."""
    assert gain_to_pain_ratio([0.02, -0.01, 0.03, -0.02]) == pytest.approx(2.0 / 3.0)
    monthly = np.array([0.04, -0.03, 0.02, -0.01, 0.05])
    assert gain_to_pain_ratio(monthly, MONTH_DATES, freq="month") == pytest.approx(
        monthly.sum() / 0.04
    )
    assert np.isnan(gain_to_pain_ratio([0.01, 0.02]))
    with pytest.raises(ValueError, match="dates are required"):
        gain_to_pain_ratio([0.01], freq="month")


def test_win_loss_and_payoff_ratios() -> None:
    """Payoff divides the average win by the absolute average loss."""
    values = np.array([0.10, -0.05, 0.02, 0.0, -0.10])
    assert avg_win_return(values) == pytest.approx(0.06)
    assert avg_loss_return(values) == pytest.approx(-0.075)
    assert payoff_ratio(values) == pytest.approx(0.06 / 0.075)
    assert win_loss_ratio(values) == pytest.approx(payoff_ratio(values))
    assert np.isnan(avg_win_return([-0.1]))
    assert np.isnan(avg_loss_return([0.1]))
    assert np.isnan(payoff_ratio([0.1, 0.2]))


def test_tail_ratio() -> None:
    """The tail ratio compares the upper and absolute lower quantiles."""
    values = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    assert tail_ratio(values) == pytest.approx(0.019 / 0.019)
    assert np.isnan(tail_ratio(values, cutoff=0.5))
    assert np.isnan(tail_ratio([np.nan]))


def test_outlier_ratios() -> None:
    """Outlier ratios compare a tail quantile with the same-side mean."""
    values = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    upper = float(np.quantile(values, 0.99))
    lower = float(np.quantile(values, 0.01))
    assert outlier_win_ratio(values) == pytest.approx(upper / np.mean([0.0, 0.01, 0.02]))
    assert outlier_loss_ratio(values) == pytest.approx(lower / np.mean([-0.02, -0.01]))
    assert np.isnan(outlier_win_ratio([-0.1, -0.2]))
    assert np.isnan(outlier_loss_ratio([0.1, 0.2]))


def test_common_sense_and_cpc() -> None:
    """Composite ratios multiply their underlying primitives."""
    values = np.array([0.10, -0.05, 0.02, -0.01, 0.03])
    assert common_sense_ratio(values) == pytest.approx(profit_factor(values) * tail_ratio(values))
    assert cpc_index(values) == pytest.approx(
        profit_factor(values) * win_rate(values) * payoff_ratio(values)
    )
    assert np.isinf(common_sense_ratio([0.1, 0.2]))
    assert common_sense_ratio([0.1, 0.2], zero_loss="zero") == 0.0
    assert np.isnan(cpc_index([0.1, 0.2], zero_loss="zero"))


def test_recovery_and_ulcer() -> None:
    """Recovery and Ulcer use the legacy drawdown series."""
    values = np.array([0.10, -0.20, 0.05])
    assert recovery_factor(values) == pytest.approx(0.05 / 0.20)
    drawdown = np.array([0.0, -0.2, 1.0 - 0.924 / 1.1])
    expected = np.sqrt(np.sum(drawdown**2) / (values.size - 1))
    assert ulcer_index(values) == pytest.approx(expected)
    assert np.isnan(recovery_factor([0.01, 0.02]))
    assert np.isnan(ulcer_index([]))


def test_serenity_index() -> None:
    """The Serenity Index divides net return by the drawdown pitfall."""
    values = np.array([0.10, -0.20, 0.05, 0.03])
    assert np.isnan(serenity_index([0.01]))
    assert np.isnan(serenity_index([0.01, 0.02]))
    measured = serenity_index(values)
    assert np.isfinite(measured)
    drawdown = np.array([0.0, -0.2, 0.924 / 1.1 - 1.0, 0.95172 / 1.1 - 1.0])
    from metriq.core.metrics import conditional_value_at_risk  # noqa: PLC0415

    expected = (values.sum()) / (
        ulcer_index(values) * (-conditional_value_at_risk(drawdown) / values.std(ddof=1))
    )
    assert measured == pytest.approx(expected)


def test_recovery_and_serenity_price_inputs_match_returns() -> None:
    """Price-like samples convert to returns (no raw-level sums/std)."""
    prices = np.array([100.0, 110.0, 88.0, 92.4])
    returns = np.array([0.10, -0.20, 0.05])
    assert recovery_factor(prices) == pytest.approx(recovery_factor(returns))
    assert serenity_index(prices) == pytest.approx(serenity_index(returns))


def test_window_returns_and_cagr() -> None:
    """Calendar windows anchor on the last date; months lookbacks exclude the anchor.

    A return dated on the anchor belongs to the period ending on the anchor,
    so a trailing ``months=2`` window holds the last two monthly returns.
    ``since`` windows include the period-start date.
    """
    values = np.array([0.10, 0.05, -0.02, 0.03, 0.01])
    dates = np.array(
        ["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-28", "2024-04-30"],
        dtype="datetime64[D]",
    )
    assert window_return(values, dates, since="month") == pytest.approx(0.01)
    assert window_return(values, dates, since="year") == pytest.approx(
        np.prod(1.0 + values[1:]) - 1.0
    )
    assert window_return(values, dates, months=2) == pytest.approx(np.prod(1.0 + values[3:]) - 1.0)
    assert window_return(values, dates, months=1) == pytest.approx(values[-1])
    assert window_return(values, dates, months=12, compounded=False) == pytest.approx(values.sum())
    assert window_return(values, dates, months=0) == 0.0
    assert window_return([], np.array([], dtype="datetime64[D]"), months=1) == 0.0
    expected = annualized_total(np.prod(1.0 + values[3:]) - 1.0, 2.0 / 252.0)
    assert window_cagr(values, dates, months=2, annualization=252) == pytest.approx(expected)
    assert np.isnan(window_cagr([], np.array([], dtype="datetime64[D]"), months=1))


def test_window_return_rejects_bool_months() -> None:
    """Boolean month counts are TypeErrors, not one-month windows."""
    values = np.array([0.01, 0.02])
    dates = np.array(["2024-01-31", "2024-02-29"], dtype="datetime64[D]")
    truthy = True
    with pytest.raises(TypeError, match="months must be an integer"):
        window_return(values, dates, months=cast("int", truthy))
    with pytest.raises(ValueError, match="exactly one"):
        window_return(values, dates)
    with pytest.raises(ValueError, match="exactly one"):
        window_return(values, dates, months=1, since="month")
    with pytest.raises(ValueError, match="non-negative"):
        window_return(values, dates, months=-1)
    with pytest.raises(ValueError, match="since must be"):
        window_return(values, dates, since=cast("Any", "week"))


def test_cagr_compounded_and_calmar_compounded() -> None:
    """Returns input can be summed instead of compounded."""
    values = np.array([0.10, 0.20])
    dates = np.array(["2023-01-01", "2024-01-01"], dtype="datetime64[D]")
    assert cagr(
        values, dates, kind="returns", basis="periods", annualization=2, compounded=False
    ) == pytest.approx(0.30)
    assert cagr(
        values, dates, kind="returns", basis="periods", annualization=2, compounded=True
    ) == pytest.approx(0.32)
    path = np.array([0.10, -0.05, 0.20])
    compounded = calmar(path, kind="returns", cagr_basis="periods", annualization=3)
    summed = calmar(
        path,
        kind="returns",
        cagr_basis="periods",
        annualization=3,
        compounded=False,
    )
    assert compounded != summed


def test_smart_sharpe_and_sortino() -> None:
    """The smart flag divides by the autocorrelation penalty."""
    values = np.array([0.01, -0.02, 0.03, 0.04, 0.05])
    penalty = autocorr_penalty(values)
    assert sharpe(values, smart=True) == pytest.approx(sharpe(values) / penalty)
    assert sortino(values, smart=True) == pytest.approx(sortino(values) / penalty)


def test_profit_factor_zero_loss_policies() -> None:
    """Zero-loss policies match the series and frame conventions."""
    assert profit_factor([0.1, 0.2]) == float("inf")
    assert profit_factor([0.1, 0.2], zero_loss="zero") == 0.0
    assert np.isnan(profit_factor([0.1, 0.2], zero_loss="nan"))
    assert profit_factor([0.0, 0.0]) == 0.0
    assert np.isnan(profit_factor([0.0, 0.0], zero_loss="zero"))
    with pytest.raises(ValueError, match="zero_loss"):
        profit_factor([0.1], zero_loss=cast("Any", "other"))


def test_win_rate_empty_policy() -> None:
    """The empty policy selects NaN or zero for missing samples."""
    assert np.isnan(win_rate([np.nan]))
    assert win_rate([np.nan], empty="zero") == 0.0
    with pytest.raises(ValueError, match="empty"):
        win_rate([np.nan], empty=cast("Any", "other"))


def test_value_at_risk_zero_scale_policy() -> None:
    """A zero standard deviation can yield the mean or NaN."""
    assert value_at_risk([0.0, 0.0]) == 0.0
    assert np.isnan(value_at_risk([0.0, 0.0], zero_scale="nan"))
    assert np.isnan(value_at_risk([0.01]))


def test_expected_return() -> None:
    """The expected return is the geometric mean of observed returns."""
    values = np.array([0.02, -0.01, 0.03])
    expected = np.prod(1.0 + values) ** (1.0 / 3.0) - 1.0
    assert expected_return(values) == pytest.approx(expected)
    monthly = np.array([0.04, -0.03, 0.02, -0.01, 0.05])
    expected_monthly = np.prod(1.0 + monthly) ** (1.0 / monthly.size) - 1.0
    assert expected_return(monthly) == pytest.approx(expected_monthly)
    assert np.isnan(expected_return([np.nan]))
    assert np.isnan(expected_return(np.array([-2.0, 0.5])))


def test_avg_nonzero_and_period_averages() -> None:
    """Average return excludes zeros; win/loss averages can aggregate by period."""
    values = np.array([0.10, 0.0, -0.05, 0.02])
    assert avg_nonzero_return(values) == pytest.approx(np.mean([0.10, -0.05, 0.02]))
    assert np.isnan(avg_nonzero_return([0.0, 0.0]))
    assert avg_nonzero_return([np.nan, 0.10, 0.0, -0.05]) == pytest.approx(0.025)
    assert avg_win_return(values) == pytest.approx(0.06)
    assert avg_loss_return(values) == pytest.approx(-0.05)
    assert avg_win_return(values, MONTH_DATES[:4], freq="month") == pytest.approx(0.06)
    assert avg_loss_return(values, MONTH_DATES[:4], freq="month") == pytest.approx(-0.05)


def test_profit_ratio_and_risk_return_ratio() -> None:
    """Profit ratio and risk-return ratio follow their legacy definitions."""
    values = np.array([0.10, -0.05, 0.02, 0.0])
    wins = np.array([0.10, 0.02, 0.0])
    losses = np.array([-0.05])
    win_ratio = abs(wins.mean() / wins.size)
    loss_ratio = abs(losses.mean() / losses.size)
    assert profit_ratio(values) == pytest.approx(win_ratio / loss_ratio)
    assert profit_ratio([-0.1, -0.2]) == 0.0
    assert np.isnan(profit_ratio([0.1, 0.2]))
    assert risk_return_ratio(values) == pytest.approx(values.mean() / values.std(ddof=1))
    assert np.isnan(risk_return_ratio([0.01]))
    assert np.isnan(risk_return_ratio([0.02, 0.02]))


def test_ulcer_performance_and_risk_adjusted_return() -> None:
    """UPI and risk-adjusted return divide by drawdown and exposure."""
    values = np.array([0.10, -0.20, 0.05, 0.03])
    expected_upi = (comp(values) - 0.01) / ulcer_index(values)
    assert ulcer_performance_index(values, 0.01) == pytest.approx(expected_upi)
    assert np.isnan(ulcer_performance_index([0.01, 0.02]))

    rf = 0.025
    annualization = 252.0
    excess = excess_returns(values, rf, annualization=annualization)
    expected = cagr(excess, kind="returns", basis="periods", annualization=252.0) / exposure(excess)
    assert risk_adjusted_return(
        values, rf, annualization=annualization, compounded=True
    ) == pytest.approx(expected)
    with pytest.raises(ValueError, match="cagr_periods"):
        risk_adjusted_return(values, cagr_periods=0)


def test_kelly_criterion_and_risk_of_ruin() -> None:
    """Kelly and ruin probabilities use the win rate and payoff ratio."""
    values = np.array([0.10, -0.05, 0.02, -0.01, 0.03])
    ratio = payoff_ratio(values)
    win_probability = win_rate(values)
    assert kelly_criterion(values) == pytest.approx(
        (ratio * win_probability - (1.0 - win_probability)) / ratio
    )
    assert np.isnan(kelly_criterion([0.1, 0.2]))
    assert risk_of_ruin(values) == pytest.approx(
        ((1.0 - win_probability) / (1.0 + win_probability)) ** values.size
    )
    assert risk_of_ruin([0.0, 0.0]) == 1.0
    assert risk_of_ruin([0.01, 0.02]) == 0.0


def test_benchmark_relative_metrics() -> None:
    """Correlation, R-squared, beta, alpha, information and Treynor match numpy."""
    returns = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    benchmark = np.array([0.005, -0.01, 0.02, -0.005, 0.015])
    coefficient = np.corrcoef(returns, benchmark)[0, 1]
    assert correlation(returns, benchmark) == pytest.approx(coefficient)
    assert r_squared(returns, benchmark) == pytest.approx(coefficient**2)
    covariance = np.cov(returns, benchmark)
    expected_beta = covariance[0, 1] / covariance[1, 1]
    assert beta(returns, benchmark) == pytest.approx(expected_beta)
    assert alpha(returns, benchmark, annualization=252.0) == pytest.approx(
        (returns.mean() - expected_beta * benchmark.mean()) * 252.0
    )
    active = returns - benchmark
    assert information_ratio(returns, benchmark) == pytest.approx(
        active.mean() / active.std(ddof=1)
    )
    assert treynor_ratio(returns, benchmark) == pytest.approx(comp(returns) / expected_beta)
    assert treynor_ratio(returns, [0.0] * returns.size) == 0.0
    assert np.isnan(beta(returns, [0.0] * returns.size))
    assert np.isnan(alpha(returns, [0.0] * returns.size))
    assert np.isnan(correlation([0.01], [0.02]))
    assert np.isnan(beta([0.01], [0.02]))
    assert np.isnan(alpha([0.01], [0.02]))
    assert np.isnan(information_ratio([0.01], [0.02]))
    assert information_ratio(returns, returns) == 0.0
    with pytest.raises(ValueError, match="length"):
        r_squared(returns, benchmark[:-1])


def test_consecutive_runs() -> None:
    """Consecutive counts report the longest positive or negative streak."""
    values = np.array([0.01, 0.02, -0.01, -0.02, -0.03, 0.0, 0.04])
    assert consecutive_wins(values) == 2
    assert consecutive_losses(values) == 3
    assert consecutive_wins([np.nan, np.nan]) == 0
    assert consecutive_losses([]) == 0


def test_smart_penalty_override() -> None:
    """A shared autocorrelation penalty adjusts a whole frame consistently."""
    values = np.array([0.01, -0.02, 0.03, 0.04, 0.05])
    base_sharpe = sharpe(values, smart=False)
    assert sharpe(values, smart=True, smart_penalty=2.0) == pytest.approx(base_sharpe / 2.0)
    base_sortino = sortino(values, smart=False)
    assert sortino(values, smart=True, smart_penalty=2.0) == pytest.approx(base_sortino / 2.0)
    assert adjusted_sortino(values, smart=True, smart_penalty=2.0) == pytest.approx(
        base_sortino / 2.0 / np.sqrt(2.0)
    )
