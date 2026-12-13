"""Generalized Pareto tail risk estimate tests."""

from __future__ import annotations

import numpy as np
import pytest

from metriq.core.gpd import _gpd_var, gpd_risk_estimates, gpd_risk_estimates_aligned

pytestmark = pytest.mark.unit

MIXED_RETURNS = np.array([np.nan, 1.0, 10.0, -4.0, 2.0, 3.0, 2.0, 1.0, -10.0]) / 100.0
NEGATIVE_RETURNS = np.array([0.0, -6.0, -7.0, -1.0, -9.0, -2.0, -6.0, -8.0, -5.0]) / 100.0

# Pinned POT output for the parity-fixture sample (seed 71, n=200).
POT_PINNED = np.array(
    [
        1.42504859e-02,
        3.31364082e-03,
        2.82740593e-05,
        1.95837064e-02,
        2.28975917e-02,
    ]
)


@pytest.mark.parametrize("size", [0, 1, 2])
def test_short_samples_return_zeros(size: int) -> None:
    """Fewer than three observations return the zero sentinel."""
    returns = np.linspace(-0.05, 0.03, size)
    result = gpd_risk_estimates(returns)
    np.testing.assert_array_equal(result, np.zeros(5))
    assert result.dtype == np.float64


def test_small_tail_samples_return_zeros() -> None:
    """Samples with fewer than ten exceedances return the zero sentinel.

    The legacy empyrical estimator extrapolated confident values from as
    few as one tail observation; textbook POT refuses to fit a tail that
    thin.  (Adapter-parity values live in the empyrical legacy module.)
    """
    np.testing.assert_array_equal(gpd_risk_estimates(NEGATIVE_RETURNS), np.zeros(5))
    np.testing.assert_array_equal(gpd_risk_estimates(MIXED_RETURNS), np.zeros(5))


def test_pot_estimates_match_pinned_sample() -> None:
    """The deterministic n=200 sample matches the pinned POT estimates."""
    returns = np.random.default_rng(71).normal(0.0005, 0.01, 200)
    result = gpd_risk_estimates(returns)
    np.testing.assert_allclose(result, POT_PINNED, rtol=1e-6, atol=1e-12)
    assert result[4] > result[3] > result[0] > 0.0


def test_pot_var_matches_normal_truth() -> None:
    """Large normal samples recover the analytic 99% VaR within tolerance."""
    returns = np.random.default_rng(0).normal(0.0, 0.01, 5000)
    result = gpd_risk_estimates(returns)
    assert result[3] == pytest.approx(0.02326, rel=0.15)
    assert result[4] > result[3]


def test_es_is_infinite_when_shape_at_least_one() -> None:
    """Heavy Pareto tails (shape >= 1) yield infinite expected shortfall."""
    losses = np.random.default_rng(1).pareto(0.8, 5000) * 0.01
    result = gpd_risk_estimates(-losses)
    assert result[2] >= 1.0
    assert np.isfinite(result[3])
    assert np.isinf(result[4])


def test_gpd_var_zero_shape_uses_log_form() -> None:
    """The exponential (zero-shape) VaR branch uses the log formula."""
    result = _gpd_var(0.01, scale=0.005, shape=0.0, probability=0.01, total_n=1000, exceedance_n=50)
    assert result == pytest.approx(0.018047189562170503)


@pytest.mark.parametrize("var_p", [0.0, 1.0, -0.1, 1.5])
def test_var_p_must_be_a_probability(var_p: float) -> None:
    """Tail probabilities outside (0, 1) are ValueErrors."""
    with pytest.raises(ValueError, match="var_p must be"):
        gpd_risk_estimates(NEGATIVE_RETURNS, var_p=var_p)


def test_all_positive_returns_have_no_loss_tail() -> None:
    """Without losses the threshold search never finds a valid fit."""
    returns = np.array([0.01, 0.02, 0.01, 0.03, 0.005])
    np.testing.assert_array_equal(gpd_risk_estimates(returns), np.zeros(5))


def test_aligned_entry_point_matches_standard_entry_point() -> None:
    """The aligned helper applies the same estimator."""
    np.testing.assert_array_equal(
        gpd_risk_estimates_aligned(NEGATIVE_RETURNS),
        gpd_risk_estimates(NEGATIVE_RETURNS),
    )


def test_tail_probability_orders_var_and_es() -> None:
    """A rarer tail probability produces larger VaR and ES estimates."""
    returns = np.random.default_rng(3).normal(0.0, 0.01, 400)
    rare = gpd_risk_estimates(returns, var_p=0.01)
    common = gpd_risk_estimates(returns, var_p=0.05)
    assert rare.shape == common.shape == (5,)
    assert np.isfinite(rare).all()
    assert np.isfinite(common).all()
    assert rare[3] > common[3]
    assert rare[4] > common[4]


def test_non_1d_input_raises() -> None:
    """The estimator accepts only a one-dimensional return sample."""
    with pytest.raises(ValueError, match="must be 1D"):
        gpd_risk_estimates(np.zeros((2, 3)))
