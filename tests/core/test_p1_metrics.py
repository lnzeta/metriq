"""P1 metric tests: drawdown ratios, kappa, appraisal, decomposition, bull/bear."""

from __future__ import annotations

import numpy as np
import pytest

from metriq.core.benchmark import (
    appraisal_ratio,
    bear_beta,
    bull_beta,
    down_alpha_beta,
    risk_decomposition,
    timing_ratio,
    up_alpha_beta,
)
from metriq.core.metrics import (
    burke_ratio,
    kappa_ratio,
    pain_index,
    pain_ratio,
    sortino,
    sterling_ratio,
)

pytestmark = pytest.mark.unit

_ANNUALIZATION = 252.0


def _bench_and_asset() -> tuple[np.ndarray, np.ndarray]:
    """A benchmark and an asset with a known single-factor structure."""
    bench = np.array([0.01, -0.01, 0.02, -0.02, 0.005, -0.005, 0.015, -0.015])
    resid = np.array([0.001, -0.001, 0.0005, -0.0005, 0.0, 0.0002, -0.0002, 0.0])
    asset = 0.001 + 1.5 * bench + resid
    return bench, asset


def test_pain_index_hand_computed() -> None:
    """Pain Index is the mean absolute pointwise drawdown."""
    prices = np.array([100.0, 100.0, 50.0, 100.0])
    assert pain_index(prices) == pytest.approx((0.0 + 0.0 + 0.5 + 0.0) / 4)
    assert pain_index(prices[:0]) != pain_index(prices[:0])  # NaN: empty sample


def test_pain_ratio_hand_computed() -> None:
    """Pain Ratio is CAGR over the (periods-basis) Pain Index."""
    prices = np.array([100.0, 90.0, 50.0, 200.0])
    growth = 2.0 ** (1.0 / 3.0) - 1.0
    pain = (0.0 + 0.1 + 0.5 + 0.0) / 4
    result = pain_ratio(prices, kind="prices", annualization=1.0, cagr_basis="periods")
    assert result == pytest.approx(growth / pain)
    rising = np.array([100.0, 101.0, 102.0])
    assert np.isnan(pain_ratio(rising, kind="prices", annualization=1.0, cagr_basis="periods"))


def test_sterling_ratio_hand_computed() -> None:
    """Sterling averages the deepest episode troughs plus the adjustment."""
    prices = np.array([100.0, 50.0, 100.0, 80.0, 200.0])
    growth = 2.0 ** (1.0 / 4.0) - 1.0
    # Two episodes with troughs -0.5 and -0.2: largest=3 averages both.
    assert sterling_ratio(
        prices, kind="prices", annualization=1.0, cagr_basis="periods"
    ) == pytest.approx(growth / (0.35 + 0.1))
    assert sterling_ratio(
        prices, kind="prices", annualization=1.0, cagr_basis="periods", largest_drawdowns=1
    ) == pytest.approx(growth / (0.5 + 0.1))
    assert sterling_ratio(
        prices,
        kind="prices",
        annualization=1.0,
        cagr_basis="periods",
        largest_drawdowns=1,
        adjustment=0.0,
    ) == pytest.approx(growth / 0.5)


def test_sterling_ratio_invalid_arguments() -> None:
    """Non-positive counts and negative adjustments are rejected."""
    prices = np.array([100.0, 90.0])
    with pytest.raises(ValueError, match="largest_drawdowns"):
        sterling_ratio(prices, largest_drawdowns=0)
    with pytest.raises(ValueError, match="largest_drawdowns"):
        sterling_ratio(prices, largest_drawdowns=1.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="adjustment"):
        sterling_ratio(prices, adjustment=-0.1)


def test_burke_ratio_hand_computed() -> None:
    """Modified Burke divides by RMS drawdown; classic by root sum of squares."""
    prices = np.array([100.0, 50.0, 100.0, 200.0])
    growth = 2.0 ** (1.0 / 3.0) - 1.0
    assert burke_ratio(
        prices, kind="prices", annualization=1.0, cagr_basis="periods"
    ) == pytest.approx(growth / 0.25)
    assert burke_ratio(
        prices, kind="prices", annualization=1.0, cagr_basis="periods", modified=False
    ) == pytest.approx(growth / 0.5)
    rising = np.array([100.0, 101.0, 102.0])
    assert np.isnan(burke_ratio(rising, kind="prices", annualization=1.0, cagr_basis="periods"))


def test_kappa_ratio_order_two_is_sortino() -> None:
    """Kappa of order 2 reproduces the Sortino ratio at matched settings."""
    returns = np.array([-0.02, 0.01, 0.03, -0.01, 0.02, -0.005])
    assert kappa_ratio(returns, order=2.0) == pytest.approx(sortino(returns))
    assert kappa_ratio(returns, rf=0.05, order=2.0) == pytest.approx(sortino(returns, rf=0.05))
    assert kappa_ratio(returns, order=2.0, annualize=False) == pytest.approx(
        sortino(returns, annualize=False)
    )


def test_kappa_ratio_hand_computed() -> None:
    """Kappa of order 3 uses the third lower partial moment over all observations."""
    returns = np.array([-0.02, 0.01, 0.03, -0.01, 0.02])
    downside = np.array([0.02, 0.0, 0.0, 0.01, 0.0])
    expected = float(returns.mean()) / float(np.mean(downside**3) ** (1.0 / 3.0))
    assert kappa_ratio(returns, order=3.0, annualize=False) == pytest.approx(expected)
    assert kappa_ratio(returns, order=3.0) == pytest.approx(expected * np.sqrt(252.0))
    assert np.isnan(kappa_ratio(np.array([0.01, 0.02, 0.01]), order=3.0))


@pytest.mark.parametrize("order", [0.0, -1.0, float("inf"), float("nan")])
def test_kappa_ratio_invalid_order(order: float) -> None:
    """Non-positive or non-finite orders are rejected."""
    with pytest.raises(ValueError, match="order"):
        kappa_ratio(np.array([0.01, -0.01]), order=order)


def test_risk_decomposition_hand_computed() -> None:
    """Systematic/specific/total risk follow the single-factor split."""
    bench, asset = _bench_and_asset()
    beta = float(np.cov(asset, bench, ddof=1)[0, 1] / np.var(bench, ddof=1))
    residuals = asset - beta * bench
    scale = np.sqrt(_ANNUALIZATION)
    systematic = beta * float(np.std(bench, ddof=1)) * scale
    specific = float(np.std(residuals, ddof=1)) * scale
    total = float(np.sqrt(systematic**2 + specific**2))

    result = risk_decomposition(asset, bench)
    assert result.systematic_risk == pytest.approx(systematic)
    assert result.specific_risk == pytest.approx(specific)
    assert result.total_risk == pytest.approx(total)
    assert result.total_risk**2 == pytest.approx(
        result.systematic_risk**2 + result.specific_risk**2
    )


def test_risk_decomposition_edge_cases() -> None:
    """Perfect fits have no specific risk; short/constant benchmarks give NaN."""
    bench = np.array([0.01, -0.01, 0.02, -0.02, 0.005])
    perfect = risk_decomposition(2.0 * bench, bench)
    assert perfect.specific_risk == pytest.approx(0.0, abs=1e-15)
    assert perfect.systematic_risk == pytest.approx(
        2.0 * float(np.std(bench, ddof=1)) * np.sqrt(_ANNUALIZATION)
    )
    short = risk_decomposition(np.array([0.01, 0.02]), np.array([0.01, -0.01]))
    assert np.isnan(short.total_risk)
    constant = risk_decomposition(np.array([0.01, 0.02, 0.03]), np.array([0.01, 0.01, 0.01]))
    assert np.isnan(constant.systematic_risk)


def test_appraisal_ratio_hand_computed() -> None:
    """Appraisal is annualized arithmetic alpha over annualized specific risk."""
    bench, asset = _bench_and_asset()
    beta = float(np.cov(asset, bench, ddof=1)[0, 1] / np.var(bench, ddof=1))
    alpha_pp = float(np.mean(asset - beta * bench))
    specific_ann = float(np.std(asset - beta * bench, ddof=1)) * np.sqrt(_ANNUALIZATION)
    expected = alpha_pp * _ANNUALIZATION / specific_ann
    assert appraisal_ratio(asset, bench) == pytest.approx(expected)
    assert np.isnan(appraisal_ratio(2.0 * bench, bench))


def test_bull_bear_beta_and_timing_ratio() -> None:
    """Bull/bear betas are the up/down betas; timing is their ratio."""
    bench, asset = _bench_and_asset()
    assert bull_beta(asset, bench) == pytest.approx(up_alpha_beta(asset, bench)[1])
    assert bear_beta(asset, bench) == pytest.approx(down_alpha_beta(asset, bench)[1])
    assert timing_ratio(asset, bench) == pytest.approx(
        bull_beta(asset, bench) / bear_beta(asset, bench)
    )


def test_timing_ratio_known_value_and_zero_bear() -> None:
    """A 2.0 bull beta over a 0.5 bear beta gives a Timing Ratio of 4."""
    bench = np.array([0.01, 0.02, -0.01, -0.02, 0.01, -0.01])
    asset = np.array([0.02, 0.04, -0.005, -0.01, 0.02, -0.005])
    assert bull_beta(asset, bench) == pytest.approx(2.0)
    assert bear_beta(asset, bench) == pytest.approx(0.5)
    assert timing_ratio(asset, bench) == pytest.approx(4.0)

    flat_bear = np.array([0.02, 0.04, 0.0, 0.0, 0.02, 0.0])
    assert bear_beta(flat_bear, bench) == pytest.approx(0.0)
    assert np.isnan(timing_ratio(flat_bear, bench))


def test_drawdown_ratios_accept_returns_kind() -> None:
    """Returns input is rebuilt to prices for drawdown-ratio denominators."""
    returns = np.array([0.1, -0.5, 0.1, 0.1])
    growth = float(np.prod(1.0 + returns) ** 0.25 - 1.0)
    pain = (0.0 + 0.5 + 0.45 + 0.395) / 4
    result = pain_ratio(returns, kind="returns", annualization=1.0, cagr_basis="periods")
    assert result == pytest.approx(growth / pain)


def test_sterling_ratio_no_drawdown() -> None:
    """Without episodes the Sterling denominator is just the adjustment."""
    rising = np.array([100.0, 110.0, 121.0])
    growth = 1.21 ** (1.0 / 2.0) - 1.0
    result = sterling_ratio(rising, kind="prices", annualization=1.0, cagr_basis="periods")
    assert result == pytest.approx(growth / 0.1)
    assert np.isnan(
        sterling_ratio(
            rising,
            kind="prices",
            annualization=1.0,
            cagr_basis="periods",
            adjustment=0.0,
        )
    )


def test_drawdown_ratios_empty_and_open_episode() -> None:
    """Empty samples give NaN; a final unrecovered episode still counts."""
    empty = np.array([])
    assert np.isnan(sterling_ratio(empty, kind="prices", annualization=1.0, cagr_basis="periods"))
    assert np.isnan(burke_ratio(empty, kind="prices", annualization=1.0, cagr_basis="periods"))
    result = sterling_ratio(
        np.array([100.0, 50.0]),
        kind="prices",
        annualization=1.0,
        cagr_basis="periods",
        largest_drawdowns=1,
        adjustment=0.0,
    )
    assert result == pytest.approx(-1.0)
    assert np.isnan(kappa_ratio(np.array([np.nan, np.nan])))


def test_appraisal_ratio_undefined_cases() -> None:
    """Short samples and constant benchmarks leave appraisal undefined."""
    assert np.isnan(appraisal_ratio(np.array([0.01, 0.02]), np.array([0.01, -0.01])))
    assert np.isnan(appraisal_ratio(np.array([0.01, 0.02, 0.03]), np.array([0.01, 0.01, 0.01])))


def test_risk_decomposition_overflow_is_nan() -> None:
    """Overflowing variances/residuals degrade to all-NaN, not an exception."""
    bench = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    with np.errstate(over="ignore", invalid="ignore"):
        huge_perfect = risk_decomposition(1e200 * bench, bench)
        huge_bench = risk_decomposition(1e200 * bench, 1e200 * bench)
    assert np.isnan(huge_perfect.total_risk)
    assert np.isnan(huge_bench.total_risk)
