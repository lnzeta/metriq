"""Monte Carlo resampling and distribution summary tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from metriq.core.montecarlo import (
    MonteCarloPaths,
    bust_probability,
    goal_probability,
    max_drawdown_stats,
    montecarlo_cagr,
    montecarlo_drawdown,
    montecarlo_paths,
    montecarlo_sharpe,
    terminal_stats,
)

pytestmark = pytest.mark.unit

RETURNS = np.array(
    [0.01, -0.02, 0.03, -0.01, 0.02, -0.005, 0.015, -0.025, 0.005, 0.01, -0.01, 0.02],
)


def _expected_paths(
    returns: np.ndarray,
    *,
    sims: int,
    seed: int,
) -> np.ndarray:
    """Rebuild the expected column layout and RNG draw."""
    rng = np.random.default_rng(seed)
    simulated = np.empty((returns.size, sims))
    simulated[:, 0] = returns
    for column in range(1, sims):
        simulated[:, column] = rng.permutation(returns)
    return np.cumprod(1.0 + simulated, axis=0)


def test_paths_match_expected_construction() -> None:
    """The first column is original and permutations use default_rng."""
    paths = montecarlo_paths(RETURNS, sims=6, seed=42)
    expected = _expected_paths(RETURNS, sims=6, seed=42)
    assert paths.data.shape == (RETURNS.size, 6)
    np.testing.assert_array_equal(paths.data, expected)
    np.testing.assert_array_equal(paths.original, expected[:, 0])
    np.testing.assert_array_equal(paths.data[:, 0], np.cumprod(1.0 + RETURNS))


def test_paths_are_deterministic_per_seed() -> None:
    """Repeated runs with the same seed produce identical paths."""
    first = montecarlo_paths(RETURNS, sims=20, seed=7)
    second = montecarlo_paths(RETURNS, sims=20, seed=7)
    third = montecarlo_paths(RETURNS, sims=20, seed=8)
    np.testing.assert_array_equal(first.data, second.data)
    assert not np.array_equal(first.data, third.data)


@pytest.mark.parametrize("sims", [0, -1])
def test_paths_reject_nonpositive_sims(sims: int) -> None:
    """At least the original path must be requested."""
    with pytest.raises(ValueError, match="sims must be at least 1"):
        montecarlo_paths(RETURNS, sims=sims)


@pytest.mark.parametrize("sims", [2.5, True, "3"])
def test_paths_reject_non_integer_sims(sims: object) -> None:
    """Non-integer sims counts are TypeErrors, not downstream accidents."""
    with pytest.raises(TypeError, match="sims must be an integer"):
        montecarlo_paths(RETURNS, sims=cast("int", sims))


def test_terminal_stats_single_path_std_is_nan() -> None:
    """A single simulated path has no sample standard deviation."""
    paths = montecarlo_paths(RETURNS, sims=1, seed=1)
    assert np.isnan(terminal_stats(paths)["std"])


def test_paths_reject_invalid_returns() -> None:
    """Inputs must be non-empty, 1D, and finite."""
    with pytest.raises(ValueError, match="must not be empty"):
        montecarlo_paths(np.empty(0))
    with pytest.raises(ValueError, match="must be 1D"):
        montecarlo_paths(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        montecarlo_paths(np.array([0.01, np.nan, 0.02]))


def test_terminal_stats_keys_and_values() -> None:
    """Terminal statistics report cumulative returns for every simulation."""
    paths = montecarlo_paths(RETURNS, sims=50, seed=3)
    stats = terminal_stats(paths)
    assert set(stats) == {
        "min",
        "max",
        "mean",
        "median",
        "std",
        "percentile_5",
        "percentile_25",
        "percentile_75",
        "percentile_95",
    }
    terminal = paths.data[-1] - 1.0
    assert stats["mean"] == pytest.approx(float(np.mean(terminal)))
    assert stats["median"] == pytest.approx(float(np.median(terminal)))
    assert stats["std"] == pytest.approx(float(np.std(terminal, ddof=1)))
    assert stats["percentile_5"] == pytest.approx(float(np.percentile(terminal, 5)))
    assert all(isinstance(value, float) for value in stats.values())


def test_max_drawdown_stats_keys_and_values() -> None:
    """Drawdown statistics are computed from cumulative wealth paths."""
    paths = montecarlo_paths(RETURNS, sims=50, seed=4)
    stats = max_drawdown_stats(paths)
    assert set(stats) == {
        "min",
        "max",
        "mean",
        "median",
        "std",
        "percentile_5",
        "percentile_95",
    }
    drawdowns = montecarlo_drawdown(RETURNS, sims=50, seed=4)
    assert stats["mean"] == pytest.approx(float(np.mean(drawdowns)))
    assert stats["min"] == pytest.approx(float(np.min(drawdowns)))
    assert -1.0 <= stats["min"] <= stats["max"] <= 0.0


def test_probabilities_are_bounded_and_use_stored_thresholds() -> None:
    """Bust/goal probabilities are fractions in [0, 1]."""
    paths = montecarlo_paths(RETURNS, sims=100, seed=5)
    assert bust_probability(paths, 0.0) == pytest.approx(1.0)
    assert goal_probability(paths, -10.0) == pytest.approx(1.0)
    assert goal_probability(paths, 10.0) == pytest.approx(0.0)
    for threshold in (-0.5, -0.05, -0.01):
        probability = bust_probability(paths, threshold)
        assert 0.0 <= probability <= 1.0
    stored = MonteCarloPaths(
        data=paths.data,
        original=paths.original,
        bust_threshold=-0.02,
        goal_threshold=0.0,
    )
    assert bust_probability(stored) == bust_probability(paths, -0.02)
    assert goal_probability(stored) == goal_probability(paths, 0.0)
    with pytest.raises(ValueError, match="bust threshold"):
        bust_probability(paths)
    with pytest.raises(ValueError, match="goal threshold"):
        goal_probability(paths)


def test_sharpe_distribution_matches_formula_and_seed() -> None:
    """Sharpe values follow the documented percentage-change annualization."""
    paths = montecarlo_paths(RETURNS, sims=30, seed=11)
    values = montecarlo_sharpe(RETURNS, sims=30, seed=11)
    growth = paths.data
    simple = (growth[1:] - growth[:-1]) / growth[:-1]
    expected = np.mean(simple, axis=0) / np.std(simple, axis=0, ddof=1) * np.sqrt(252.0)
    assert values.shape == (30,)
    np.testing.assert_allclose(values, expected)
    np.testing.assert_array_equal(
        values,
        montecarlo_sharpe(RETURNS, sims=30, seed=11),
    )


def test_sharpe_respects_rf_and_periods() -> None:
    """The risk-free rate and annualization can change the distribution."""
    base = montecarlo_sharpe(RETURNS, sims=10, seed=2)
    adjusted = montecarlo_sharpe(RETURNS, sims=10, rf=0.02, periods=12, seed=2)
    assert base.shape == adjusted.shape
    assert not np.allclose(base, adjusted)


def test_drawdown_and_cagr_distributions_are_deterministic() -> None:
    """Drawdowns and CAGRs have one value per simulation and honor the seed."""
    drawdowns = montecarlo_drawdown(RETURNS, sims=15, seed=9)
    cagrs = montecarlo_cagr(RETURNS, sims=15, seed=9)
    assert drawdowns.shape == cagrs.shape == (15,)
    assert np.all(drawdowns <= 0.0)
    assert np.all(drawdowns >= -1.0)
    assert np.all(cagrs > -1.0)
    np.testing.assert_array_equal(
        drawdowns,
        montecarlo_drawdown(RETURNS, sims=15, seed=9),
    )
    np.testing.assert_array_equal(cagrs, montecarlo_cagr(RETURNS, sims=15, seed=9))


def test_single_period_sharpe_returns_empty_distribution() -> None:
    """A single observation leaves no pct_change return to annualize."""
    values = montecarlo_sharpe(np.array([0.01]), sims=5, seed=1)
    assert values.shape == (0,)
