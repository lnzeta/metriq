"""Risk measure tests with exact and independently computed expectations."""

from __future__ import annotations

import numpy as np
import pytest

from metriq.core import risk as risk_module
from metriq.core.risk import (
    _scaled_evar,
    cdar,
    dar,
    edar,
    entropic_risk_measure,
    evar,
    first_lower_partial_moment,
    fourth_lower_partial_moment,
    gini_mean_difference,
    mean_absolute_deviation,
    validate_sample_weight,
)

pytestmark = pytest.mark.unit


def _reference_evar(
    losses: object,
    beta: float,
    sample_weight: object | None = None,
) -> float:
    """Minimize the EVaR definition over the hazard rate with a ternary search."""
    values = np.asarray(losses, dtype=np.float64)
    if sample_weight is None:
        probabilities = np.full(values.size, 1.0 / values.size)
    else:
        weights = np.asarray(sample_weight, dtype=np.float64)
        probabilities = weights / weights.sum()
    if beta == 0.0:
        return float(probabilities @ values)
    if beta == 1.0:
        return float(values.max())

    def objective(log_theta: float) -> float:
        theta = np.exp(log_theta)
        scaled = values / theta
        maximum = scaled.max()
        log_average = maximum + np.log(float((probabilities * np.exp(scaled - maximum)).sum()))
        return float(theta * (log_average - np.log1p(-beta)))

    low, high = -20.0, 20.0
    for _ in range(300):
        first = low + (high - low) / 3.0
        second = high - (high - low) / 3.0
        if objective(first) < objective(second):
            high = second
        else:
            low = first
    return objective(0.5 * (low + high))


def test_validate_sample_weight_normalizes_and_preserves_none() -> None:
    """Weights are normalized to sum to one and None means equal weights."""
    assert validate_sample_weight(None, 3) is None
    result = validate_sample_weight([1.0, 3.0], 2)
    assert result is not None
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, [0.25, 0.75])
    empty = validate_sample_weight([], 0)
    assert empty is not None
    assert empty.size == 0


def test_validate_sample_weight_keeps_all_zero_vector() -> None:
    """An all-zero vector cannot be normalized and is returned untouched."""
    result = validate_sample_weight([0.0, 0.0], 2)
    assert result is not None
    np.testing.assert_array_equal(result, [0.0, 0.0])


def test_validate_sample_weight_rejects_invalid_inputs() -> None:
    """Shape, length, finiteness, and sign are checked."""
    with pytest.raises(ValueError, match="1D"):
        validate_sample_weight(np.ones((2, 2)), 2)
    with pytest.raises(ValueError, match="same length"):
        validate_sample_weight([1.0, 2.0], 3)
    with pytest.raises(ValueError, match="nonnegative"):
        validate_sample_weight([1.0, -1.0], 2)
    with pytest.raises(ValueError, match="finite"):
        validate_sample_weight([1.0, np.nan], 2)
    with pytest.raises(ValueError, match="finite"):
        validate_sample_weight([1.0, np.inf], 2)
    with pytest.raises(TypeError, match="dtype"):
        validate_sample_weight(["a", "b"], 2)


def test_mean_absolute_deviation_exact_and_weighted() -> None:
    """MAD is the mean absolute deviation from the weighted mean."""
    assert mean_absolute_deviation([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    weighted = mean_absolute_deviation([1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 0.0, 3.0])
    assert weighted == pytest.approx(1.125)
    assert mean_absolute_deviation([5.0]) == pytest.approx(0.0)


def test_mean_absolute_deviation_drops_missing_and_zero_weights() -> None:
    """NaN observations and zero-weight observations do not contribute."""
    returns = np.array([1.0, np.nan, 100.0, 2.0])
    weights = np.array([1.0, 1.0, 0.0, 1.0])
    assert mean_absolute_deviation(returns, weights) == pytest.approx(0.5)
    assert np.isnan(mean_absolute_deviation([np.nan, np.nan]))
    assert np.isnan(mean_absolute_deviation([1.0, 2.0], [0.0, 0.0]))


def test_first_lower_partial_moment_exact_and_weighted() -> None:
    """The first lower partial moment averages only the shortfalls."""
    returns = [-1.0, 2.0, -3.0]
    assert first_lower_partial_moment(returns) == pytest.approx(4.0 / 3.0)
    assert first_lower_partial_moment(returns, threshold=0.5) == pytest.approx(5.0 / 3.0)
    assert first_lower_partial_moment(returns, sample_weight=[1.0, 1.0, 2.0]) == pytest.approx(1.75)
    assert first_lower_partial_moment(returns, sample_weight=[0.0, 1.0, 0.0]) == 0.0


def test_fourth_lower_partial_moment_exact_and_weighted() -> None:
    """The fourth lower partial moment raises shortfalls to the fourth power."""
    returns = [-1.0, 2.0, -3.0]
    assert fourth_lower_partial_moment(returns) == pytest.approx(82.0 / 3.0)
    assert fourth_lower_partial_moment(returns, threshold=0.5) == pytest.approx(
        (1.5**4 + 3.5**4) / 3.0
    )
    assert fourth_lower_partial_moment(returns, sample_weight=[1.0, 1.0, 2.0]) == pytest.approx(
        40.75
    )


def test_entropic_risk_measure_exact_and_weighted() -> None:
    """The entropic risk is theta times the log of the exponential expectation."""
    returns = [0.1, -0.1]
    expected = np.log(np.cosh(0.1) / 0.05)
    assert entropic_risk_measure(returns, theta=1.0) == pytest.approx(expected)
    expected_weighted = np.log((0.25 * np.exp(-0.1) + 0.75 * np.exp(0.1)) / 0.05)
    assert entropic_risk_measure(returns, theta=1.0, sample_weight=[1.0, 3.0]) == pytest.approx(
        expected_weighted
    )


def test_entropic_risk_measure_ignores_missing_and_zero_weights() -> None:
    """Missing and zero-weight returns are excluded before normalization."""
    returns = np.array([0.1, np.nan, -0.1, 0.2])
    weights = np.array([1.0, 4.0, 3.0, 0.0])
    expected = entropic_risk_measure([0.1, -0.1], sample_weight=[1.0, 3.0])
    assert entropic_risk_measure(returns, sample_weight=weights) == pytest.approx(expected)
    assert np.isnan(entropic_risk_measure(returns, sample_weight=np.zeros(4)))


def test_entropic_risk_measure_rejects_invalid_theta() -> None:
    """Risk aversion must be finite and strictly positive."""
    with pytest.raises(ValueError, match="theta"):
        entropic_risk_measure([0.1, -0.1], theta=0.0)
    with pytest.raises(ValueError, match="theta"):
        entropic_risk_measure([0.1, -0.1], theta=-1.0)


def test_gini_mean_difference_exact() -> None:
    """The OWA formula matches the pairwise-difference definition."""
    assert gini_mean_difference([1.0, 2.0, 3.0, 4.0]) == pytest.approx(5.0 / 3.0)
    assert gini_mean_difference([1.0, 1.0, 2.0]) == pytest.approx(2.0 / 3.0)


def test_gini_mean_difference_drops_nans_per_column() -> None:
    """NaNs are removed independently in each column."""
    values = np.column_stack(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 2.0, np.nan, 4.0],
        ]
    )
    result = gini_mean_difference(values)
    np.testing.assert_allclose(result, [5.0 / 3.0, 4.0 / 3.0])
    assert np.isnan(gini_mean_difference([1.0]))
    assert np.isnan(gini_mean_difference([np.nan]))


def test_evar_extremes_match_loss_mean_and_maximum() -> None:
    """Beta zero is the mean loss and beta one is the largest loss."""
    returns = np.array([-0.1, -0.2, 0.05, 0.1, -0.05, 0.0])
    losses = -returns
    assert evar(returns, beta=0.0) == pytest.approx(np.mean(losses))
    assert evar(returns, beta=1.0) == pytest.approx(np.max(losses))
    weights = np.array([1.0, 0.0, 2.0, 1.0, 0.0, 3.0])
    selected = np.array([0.1, -0.05, -0.1, 0.0])
    selected_weights = np.array([1.0, 2.0, 1.0, 3.0])
    assert evar(returns, beta=0.0, sample_weight=weights) == pytest.approx(
        np.average(selected, weights=selected_weights)
    )
    assert evar(returns, beta=1.0, sample_weight=weights) == pytest.approx(0.1)


def test_evar_matches_reference_minimization() -> None:
    """The root search agrees with direct minimization of the definition."""
    returns = np.array([-0.12, 0.04, -0.03, 0.15, -0.2, 0.02, -0.07])
    losses = -returns
    for beta in (0.1, 0.5, 0.9, 0.99):
        assert evar(returns, beta=beta) == pytest.approx(
            _reference_evar(losses, beta), rel=1e-7, abs=1e-9
        )
    weights = np.array([1.0, 2.0, 0.5, 3.0, 1.5, 0.25, 4.0])
    for beta in (0.5, 0.9, 0.99):
        assert evar(returns, beta=beta, sample_weight=weights) == pytest.approx(
            _reference_evar(losses, beta, weights), rel=1e-7, abs=1e-9
        )


def test_evar_uniform_weights_match_unweighted() -> None:
    """Passing equal weights preserves the unweighted result."""
    returns = np.array([-0.12, 0.04, -0.03, 0.15, -0.2, 0.02, -0.07])
    weights = np.ones(returns.size)
    for beta in (0.0, 0.5, 0.9, 1.0):
        assert evar(returns, beta=beta, sample_weight=weights) == pytest.approx(
            evar(returns, beta=beta)
        )


def test_evar_ignores_missing_and_zero_weights() -> None:
    """NaNs and zero weights select the same sample as an explicit subset."""
    returns = np.array([-0.1, np.nan, 0.05, -0.03, 0.02])
    weights = np.array([1.0, 5.0, 0.0, 2.0, 1.0])
    subset = np.array([-0.1, -0.03, 0.02])
    subset_weights = np.array([1.0, 2.0, 1.0])
    assert evar(returns, beta=0.8, sample_weight=weights) == pytest.approx(
        evar(subset, beta=0.8, sample_weight=subset_weights)
    )
    assert np.isnan(evar(returns, beta=0.8, sample_weight=np.zeros(5)))


def test_evar_supports_two_dimensional_input() -> None:
    """Each column is evaluated independently, including its own NaNs."""
    first = np.array([-0.1, -0.2, 0.05, 0.1, -0.05, 0.0])
    second = np.array([np.nan, 0.02, -0.03, 0.01, 0.0, 0.05])
    values = np.column_stack([first, second])
    weights = np.array([1.0, 0.0, 2.0, 1.0, 0.0, 3.0])
    result = evar(values, beta=0.7, sample_weight=weights)
    assert isinstance(result, np.ndarray)
    expected_first = evar(first, beta=0.7, sample_weight=weights)
    expected_second = evar(second, beta=0.7, sample_weight=weights)
    np.testing.assert_allclose(result, [expected_first, expected_second])
    all_zero = evar(values, beta=0.7, sample_weight=np.zeros(6))
    assert isinstance(all_zero, np.ndarray)
    assert np.isnan(all_zero).all()


@pytest.mark.parametrize("beta", [-0.1, 1.1, np.nan, np.inf])
def test_confidence_outside_unit_interval_is_rejected(beta: float) -> None:
    """All confidence-level entry points validate their argument."""
    with pytest.raises(ValueError, match="beta"):
        evar([0.1, -0.1], beta=beta)
    with pytest.raises(ValueError, match="beta"):
        edar([-0.1, -0.1], beta=beta)
    with pytest.raises(ValueError, match="beta"):
        dar([-0.1, -0.1], beta=beta)
    with pytest.raises(ValueError, match="beta"):
        cdar([-0.1, -0.1], beta=beta)


def test_dar_and_cdar_exact_values() -> None:
    """DaR and CDaR reproduce the empirical lower-tail mean and quantile."""
    drawdowns = np.array([-0.1, -0.2, -0.3, -0.4])
    assert dar(drawdowns, beta=0.5) == pytest.approx(0.2)
    assert cdar(drawdowns, beta=0.5) == pytest.approx(0.35)
    assert dar(drawdowns, beta=0.0) == pytest.approx(0.1)
    assert cdar(drawdowns, beta=0.0) == pytest.approx(0.25)
    assert dar(drawdowns, beta=1.0) == pytest.approx(0.4)
    assert cdar(drawdowns, beta=1.0) == pytest.approx(0.4)


def test_dar_and_cdar_support_weights() -> None:
    """Zero weights select the same observations as an explicit subset."""
    drawdowns = np.array([-0.1, -0.2, -0.3, -0.4])
    weights = np.array([1.0, 0.0, 2.0, 1.0])
    subset = np.array([-0.1, -0.3, -0.4])
    subset_weights = np.array([1.0, 2.0, 1.0])
    for beta in (0.0, 0.5, 0.9, 1.0):
        assert dar(drawdowns, beta=beta, sample_weight=weights) == pytest.approx(
            dar(subset, beta=beta, sample_weight=subset_weights)
        )
        assert cdar(drawdowns, beta=beta, sample_weight=weights) == pytest.approx(
            cdar(subset, beta=beta, sample_weight=subset_weights)
        )
    assert np.isnan(dar(drawdowns, beta=0.5, sample_weight=np.zeros(4)))
    assert np.isnan(cdar(drawdowns, beta=0.5, sample_weight=np.zeros(4)))


def test_dar_cdar_edar_monotonic_bounds() -> None:
    """DaR never exceeds CDaR, and CDaR never exceeds EDaR."""
    drawdowns = -np.linspace(0.0, 0.5, 25)
    weights = np.linspace(0.5, 2.0, 25)
    for beta in (0.0, 0.5, 0.9, 1.0):
        for sample_weight in (None, weights):
            lower = dar(drawdowns, beta=beta, sample_weight=sample_weight)
            middle = cdar(drawdowns, beta=beta, sample_weight=sample_weight)
            upper = edar(drawdowns, beta=beta, sample_weight=sample_weight)
            assert lower <= middle <= upper


def test_edar_is_evar_of_drawdowns() -> None:
    """EDaR applies the EVaR formula to the drawdown sample."""
    drawdowns = np.array([-0.1, -0.2, -0.3, -0.4])
    weights = np.array([1.0, 2.0, 1.0, 3.0])
    for beta in (0.0, 0.5, 0.95, 1.0):
        assert edar(drawdowns, beta=beta, sample_weight=weights) == pytest.approx(
            evar(drawdowns, beta=beta, sample_weight=weights)
        )
    assert np.isnan(edar(drawdowns, beta=0.5, sample_weight=np.zeros(4)))


def test_dar_cdar_edar_support_two_dimensional_input() -> None:
    """Drawdown columns are reduced independently."""
    values = np.column_stack(
        [
            [-0.1, -0.2, -0.3],
            [0.0, -0.05, -0.2],
        ]
    )
    for metric in (dar, cdar, edar):
        result = metric(values, beta=0.5)
        assert isinstance(result, np.ndarray)
        expected = [metric(values[:, index], beta=0.5) for index in range(2)]
        np.testing.assert_allclose(
            np.asarray(result, dtype=float),
            np.asarray(expected, dtype=float),
        )


def test_invalid_sample_shapes_and_values_are_rejected() -> None:
    """Samples must be 1D or 2D, finite, and numeric."""
    with pytest.raises(ValueError, match="1D or 2D"):
        evar(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="infinity"):
        evar([0.1, np.inf])
    with pytest.raises(TypeError, match="dtype"):
        evar(["a", "b"])
    with pytest.raises(ValueError, match="same length"):
        evar([0.1, -0.1], sample_weight=[1.0])


def test_empty_samples_return_nan() -> None:
    """Empty samples produce NaN instead of raising."""
    assert np.isnan(evar([]))
    assert np.isnan(mean_absolute_deviation([]))
    assert np.isnan(first_lower_partial_moment([]))
    assert np.isnan(fourth_lower_partial_moment([]))
    assert np.isnan(entropic_risk_measure([]))
    assert np.isnan(gini_mean_difference([]))
    assert np.isnan(dar([]))
    assert np.isnan(cdar([]))
    assert np.isnan(edar([]))


def test_evar_rejects_masked_input() -> None:
    """Masked return samples are rejected instead of unmasked."""
    masked = np.ma.masked_array([0.01, -0.02, 0.03], mask=[True, False, False])
    with pytest.raises(TypeError, match="MaskedArray"):
        evar(masked)


def test_scaled_evar_upper_bracket_expansion() -> None:
    """Near-maximum losses exercise the EVaR upper-bracket search."""
    losses = np.array([0.0, -1e-9, -0.4, -0.9])
    weights = np.array([0.04999, 0.95001 / 3, 0.95001 / 3, 0.95001 / 3])
    assert _scaled_evar(losses, np.log(weights), 0.95) == 0.0


def test_scaled_evar_upper_bracket_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bracket expansion past the maximum bound returns zero."""
    monkeypatch.setattr(risk_module, "_EVAR_MAX_LOG_INVERSE_TEMPERATURE", 23.0)
    losses = np.array([0.0, -1e-9, -0.4, -0.9])
    weights = np.array([0.04, 0.96 / 3, 0.96 / 3, 0.96 / 3])
    assert _scaled_evar(losses, np.log(weights), 0.95) == 0.0
