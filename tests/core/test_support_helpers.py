"""Validation and edge-path coverage for compatibility support helpers."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from metriq.core import (
    benchmark,
    empyrical_support,
    gpd,
    inference,
    pyfolio_support,
    quantstats_support,
    risk,
    rolling,
    tables,
)

pytestmark = pytest.mark.unit


def test_annualization_support_branches() -> None:
    """Annualization helpers cover empty, invalid, and zero-dispersion paths."""
    dates = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    returns = np.array([0.01, np.nan, -0.02])
    assert empyrical_support.annualization_factor("daily", 12) == 12
    with pytest.raises(ValueError, match="unsupported period"):
        empyrical_support.annualization_factor("bad", None)
    assert empyrical_support.simple_returns([]).size == 0
    assert np.isnan(empyrical_support.cum_returns_final([]))
    assert np.isnan(empyrical_support.annual_return([], 252))
    assert np.isnan(empyrical_support.annual_volatility([0.01], 252))
    assert np.isnan(empyrical_support.sharpe_ratio([0.01], 0.0, 252))
    assert np.isnan(empyrical_support.sortino_ratio([], 0.0, 252))
    assert np.isnan(empyrical_support.max_drawdown([]))
    assert np.isnan(empyrical_support.calmar_ratio([0.01, 0.02], 252))
    assert np.isnan(empyrical_support.omega_ratio([], 0.0, 0.0, 252))
    assert np.isnan(empyrical_support.omega_ratio(returns, 0.0, -2.0, 252))
    assert np.isnan(empyrical_support.value_at_risk([]))
    assert np.isnan(empyrical_support.conditional_value_at_risk([]))
    with pytest.raises(ValueError, match="convert_to"):
        empyrical_support.aggregate_returns(returns, dates, "bad")
    assert empyrical_support.aggregate_returns([], [], "weekly")[0].size == 0
    for frequency in ("weekly", "monthly", "quarterly", "yearly"):
        assert len(empyrical_support.aggregate_labels(dates, frequency)) == 3
    with pytest.raises(ValueError, match="convert_to"):
        empyrical_support.aggregate_labels(dates, "bad")
    with pytest.raises(ValueError, match="window"):
        empyrical_support.rolling_start(0)
    assert empyrical_support.drawdown_series(returns).shape == returns.shape


def test_timeseries_support_branches() -> None:
    """Timeseries helpers cover empty, short, and unrecovered paths."""
    returns = np.array([0.01, -0.02, 0.03, -0.01])
    assert np.isfinite(pyfolio_support.var_cov_var_normal(100.0, 0.95))
    assert np.isnan(pyfolio_support.value_at_risk([0.01]))
    assert pyfolio_support.underwater(returns).shape == returns.shape
    assert pyfolio_support.max_drawdown_indices([]) == (-1, -1, -1)
    assert pyfolio_support.top_drawdown_indices([], top=3) == []
    with pytest.raises(ValueError, match="top"):
        pyfolio_support.top_drawdown_indices(returns, top=0)
    assert pyfolio_support.top_drawdown_indices([-0.1, -0.2, -0.3], top=3)
    assert pyfolio_support.drawdown_depth([-0.1], 0) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="n_obs"):
        pyfolio_support.bootstrap_indices(0)
    with pytest.raises(ValueError, match="n_samples"):
        pyfolio_support.bootstrap_indices(2, n_samples=0)
    with pytest.raises(ValueError, match="at least one"):
        pyfolio_support.simulate_paths([], 2)
    with pytest.raises(ValueError, match="non-negative"):
        pyfolio_support.simulate_paths([0.01], 2, num_samples=0)
    paths = pyfolio_support.simulate_paths([0.01, -0.01], 3, num_samples=2, random_seed=1)
    assert paths.shape == (2, 3)
    with pytest.raises(ValueError, match="2D"):
        pyfolio_support.summarize_paths([0.01])
    assert (
        pyfolio_support.distribution_stats([])["mean"]
        != pyfolio_support.distribution_stats([])["mean"]
    )
    assert (
        np.isnan(pyfolio_support.normalize_relative([])[0])
        if pyfolio_support.normalize_relative([]).size
        else True
    )
    assert np.isnan(pyfolio_support.normalize_relative([0.0, 0.01])[0])
    assert np.isfinite(pyfolio_support.common_sense_ratio(returns, 0.1))
    assert np.isnan(pyfolio_support.scipy_skew([]))
    assert np.isnan(pyfolio_support.scipy_kurtosis([0.01, 0.01]))
    assert pyfolio_support.rolling_span(20) == 21
    assert pyfolio_support.window_bounds(10, 5) == (5, 11)
    assert pyfolio_support.nan_fraction([]) == 0.0
    assert pyfolio_support.nan_fraction([1.0, np.nan]) == 0.5


def test_table_support_branches() -> None:
    """Table helpers cover empty and invalid paths."""
    dates = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    values = np.array([0.01, -0.02, 0.03])
    with pytest.raises(ValueError, match="window"):
        quantstats_support.rolling_rank(values, 0)
    assert quantstats_support.rolling_rank(values, 10).shape == values.shape
    assert quantstats_support.outliers([]).size == 0
    assert quantstats_support.remove_outliers([]).size == 0
    assert np.isnan(quantstats_support.probabilistic_ratio(0.1, [0.01], 252))
    assert np.isnan(quantstats_support.probabilistic_ratio(0.1, [0.01, 0.01, 0.01], 252))
    payload = quantstats_support.distribution_payload(values, dates)
    assert set(payload) == {"Daily", "Weekly", "Monthly", "Quarterly", "Yearly"}
    empty = quantstats_support.distribution_payload([], [])
    assert empty["Daily"]["values"] == []
    assert quantstats_support.montecarlo_terminal_stats([])["mean"] != 0.0
    assert np.isnan(quantstats_support.log_return_std([0.01]))
    multiplier, won = quantstats_support.compare_extra([0.01, 0.02], [0.0, 0.01])
    assert np.isnan(multiplier[0])
    assert won == ["+", "+"]
    assert np.isnan(quantstats_support.montecarlo_distribution([])["mean"])


def test_rolling_rank_matches_naive_reference() -> None:
    """Chunked sliding-window ranks match the per-position definition."""
    rng = np.random.default_rng(4)
    for _trial in range(20):
        size = int(rng.integers(0, 60))
        window = int(rng.integers(1, 15))
        values = rng.normal(0.0, 1.0, size)
        if size > 5:
            values[2] = np.nan
            values[-1] = np.nan
            values[3] = values[1]
        expected = np.full(size, np.nan)
        for position in range(size):
            chunk = values[max(0, position - window + 1) : position + 1]
            observed = chunk[~np.isnan(chunk)]
            if observed.size == 0:
                continue
            last = observed[-1]
            less = np.count_nonzero(observed < last)
            equal = np.count_nonzero(observed == last)
            expected[position] = (less + 0.5 * (equal + 1.0)) / observed.size * 100.0
        np.testing.assert_allclose(
            quantstats_support.rolling_rank(values, window), expected, equal_nan=True
        )


def test_table_branches() -> None:
    """Table helpers cover empty, weekly, yearly, and invalid aggregate paths."""
    dates = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    assert np.isnan(tables.distribution_summary([])["Daily_mean"])
    with pytest.raises(ValueError, match="unsupported aggregate"):
        tables.compare_table([0.01], [0.0], aggregate="bad")
    for aggregate in ("D", "W", "M", "Q", "Y"):
        tables.compare_table([0.01, 0.02], [0.0, 0.01], aggregate=aggregate, dates=dates[:2])
    assert tables.compare_table([], [], aggregate="D")[0] == []
    table = tables.monthly_returns_table([0.01, -0.02], dates[:2])
    assert table.values.shape[0] == 1


def test_risk_validation_and_tail_branches() -> None:
    """Risk helpers cover validation and beta boundary branches."""
    with pytest.raises(ValueError, match="nonnegative"):
        risk.validate_sample_weight([-1.0], 1)
    with pytest.raises(ValueError, match="length"):
        risk.validate_sample_weight([1.0], 2)
    with pytest.raises(ValueError, match="finite"):
        risk.validate_sample_weight([np.inf], 1)
    with pytest.raises(ValueError, match="beta"):
        risk.evar([0.01], beta=2.0)
    with pytest.raises(ValueError, match="positive"):
        risk.entropic_risk_measure([0.01], theta=0.0)
    values = np.array([0.01, -0.02, 0.03])
    assert risk._logsumexp(np.array([np.inf])) == np.inf
    assert risk._logsumexp(np.array([-np.inf])) == -np.inf
    for function in (risk.dar, risk.cdar, risk.edar):
        assert np.isfinite(function(values, beta=0.0))
        assert np.isfinite(function(values, beta=1.0))
        assert np.isfinite(function(values, sample_weight=np.ones(3)))


def test_gpd_private_branches() -> None:
    """GPD internals cover zero-scale, zero-shape, and infinite-ES branches."""
    tail = np.array([0.1, 0.2, 0.3])
    assert gpd._gpd_negative_loglikelihood(np.array([1.0, 0.0]), tail) > 0
    assert gpd._gpd_loglikelihood_scale_and_shape(0.0, 1.0, tail) < 0
    assert gpd._gpd_loglikelihood_scale_only(-1.0, tail) < 0
    assert gpd._gpd_var(
        0.1, scale=1.0, shape=0.0, probability=0.01, total_n=10, exceedance_n=2
    ) == pytest.approx(3.095732273553991)
    assert np.isinf(gpd._gpd_es(1.0, 0.1, 1.0, 1.0))
    simplex = gpd._initial_simplex(np.array([0.0, 1.0]))
    assert simplex.shape == (3, 2)
    assert gpd._fit_tail(np.array([])) is None
    assert gpd.gpd_risk_estimates([0.01, 0.02]).size == 5


def test_rolling_validation_branches() -> None:
    """Rolling helpers cover invalid options and empty windows."""
    values = np.array([0.01, -0.02, 0.03, 0.01])
    with pytest.raises(ValueError, match="nan_policy"):
        rolling.rolling_sharpe(values, 2, nan_policy="bad")
    with pytest.raises(TypeError, match="window"):
        rolling.rolling_sharpe(values, True)  # noqa: FBT003
    with pytest.raises(ValueError, match="window"):
        rolling.rolling_sharpe(values, 0)
    with pytest.raises(ValueError, match="min_periods"):
        rolling.rolling_sharpe(values, 2, min_periods=0)
    with pytest.raises(ValueError, match="min_periods"):
        rolling.rolling_sharpe(values, 2, min_periods=9)
    with pytest.raises(ValueError, match="annualization"):
        rolling.rolling_sharpe(values, 2, annualization=0.0)
    with pytest.raises(ValueError, match="ddof"):
        rolling.rolling_alpha(values, values, 2, ddof=-1)
    with pytest.raises(ValueError, match="alpha_basis"):
        rolling.rolling_alpha_beta(values, values, 2, alpha_basis="bad")
    assert np.asarray(rolling.rolling_volatility([], 2)).size == 0
    assert rolling._mean_of(values, np.zeros(4, dtype=bool)) == 0.0
    assert rolling._padded_windows(np.array([]), 2).shape == (0, 2)


def test_inference_validation_and_edge_branches() -> None:
    """Inference helpers cover invalid methods, lags, and degenerate samples."""
    returns = np.array([0.01, -0.02, 0.03, 0.01])
    with pytest.raises(ValueError, match="method"):
        inference.sharpe_confidence_interval(returns, method="bad")
    with pytest.raises(ValueError, match="confidence"):
        inference.sharpe_confidence_interval(returns, confidence=2.0)
    with pytest.raises(ValueError, match="lags"):
        inference.sharpe_confidence_interval(returns, method="hac", n_lags=-1)
    assert np.isnan(inference.sharpe_confidence_interval([0.01]).sr_an)
    long_returns = np.tile(returns, 6)
    assert np.isnan(inference.sharpe_difference_test(long_returns, long_returns).difference)
    with pytest.raises(ValueError, match="at least 1"):
        inference.expected_max_sharpe_ratio(0, 0.1)
    with pytest.raises(ValueError, match="non-negative"):
        inference.expected_max_sharpe_ratio(1, -0.1)
    assert np.isnan(inference.deflated_sharpe_ratio([0.01, 0.02], []))
    assert np.isnan(inference.deflated_sharpe_ratio([0.01, 0.02], [np.inf]))


def test_benchmark_validation_and_empty_branches() -> None:
    """Benchmark helpers cover empty and mismatched inputs."""
    with pytest.raises(ValueError, match="does not match"):
        benchmark.excess_sharpe([0.01], [0.01, 0.02])
    assert np.isnan(benchmark.downside_risk([]))
    assert np.isnan(benchmark.stability_of_timeseries([0.01]))
    assert np.isnan(benchmark.beta_fragility_heuristic([0.01], [0.01]))


def test_additional_support_edge_paths() -> None:
    """Cover remaining constant, empty, and invalid branches."""
    assert np.isnan(pyfolio_support.scipy_skew([0.01, 0.01]))
    assert np.isnan(pyfolio_support.scipy_kurtosis([]))
    assert np.isnan(pyfolio_support.scipy_kurtosis([0.01, 0.01]))
    assert pyfolio_support.normalize_path([0.01, -0.02]).shape == (2,)
    assert quantstats_support.log_returns([100.0, 101.0], prices=True).shape == (2,)
    assert np.isnan(quantstats_support.rolling_rank([np.nan, 0.01], 2)[0])
    three_dates = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    payload = quantstats_support.distribution_payload(
        [0.01, np.nan, 0.02], three_dates, compounded=True
    )
    assert "Daily" in payload
    assert (
        tables._weekly_values(
            np.array([]), np.array([], dtype="datetime64[ns]"), compounded=True
        ).size
        == 0
    )
    assert (
        tables.compare_table([], [], aggregate="W", dates=np.array([], dtype="datetime64[ns]"))[0]
        == []
    )
    assert benchmark.stability_of_timeseries([0.01, 0.01]) == pytest.approx(1.0)
    assert all(np.isnan(value) for value in benchmark.alpha_beta([0.01], [0.01]))
    assert all(
        np.isnan(value) for value in benchmark.alpha_beta([0.01, 0.02], [0.01, 0.02], ddof=5)
    )
    assert all(np.isnan(value) for value in benchmark.alpha_beta([0.01, 0.01], [0.01, 0.01]))
    assert benchmark.beta_fragility_heuristic(
        [0.01, 0.02, 0.03], [0.01, 0.01, 0.01]
    ) == pytest.approx(0.0)
    assert np.isnan(benchmark.downside_risk([]))
    assert np.isnan(benchmark.excess_sharpe([0.01], [0.01]))
    assert np.isnan(risk.evar([], beta=0.5))
    assert np.isnan(risk.evar([0.01], beta=0.5, sample_weight=[0.0]))
    with pytest.raises(ValueError, match="between 0 and 1"):
        risk.evar([0.01], beta=-1.0)
    with pytest.raises(ValueError, match="length"):
        risk.validate_sample_weight([1.0], 2)
    assert np.isinf(gpd._gpd_es(1.0, 0.1, 1.0, 2.0))
    assert np.isnan(inference.probabilistic_sharpe_ratio([0.01, 0.02]))
    with pytest.raises(ValueError, match="does not match"):
        inference.sharpe_difference_test([0.01], [0.01, 0.02])
    with pytest.raises(ValueError, match="lags"):
        inference.sharpe_difference_test(np.ones(30), np.ones(30), n_lags=-1)
    assert np.isnan(inference.sharpe_difference_test(np.ones(30), np.ones(30)).difference)
    with pytest.raises(ValueError, match="finite"):
        inference.expected_max_sharpe_ratio(1, 0.0, float("nan"))


def test_remaining_numeric_edge_paths() -> None:
    """Exercise remaining non-finite, invalid-type, and empty branches."""
    assert np.isnan(benchmark.stability_of_timeseries([-1.0, 0.1]))
    assert all(np.isnan(value) for value in benchmark.alpha_beta([0.01], [0.01]))
    assert all(np.isnan(value) for value in benchmark.alpha_beta([1e308, -1e308], [0.01, -0.01]))
    assert all(
        np.isnan(value)
        for value in benchmark.alpha_beta([-2.0, -2.0], [0.0, 0.0], annualization=0.5)
    )
    assert empyrical_support.sharpe_ratio([0.01, 0.01], 0.0, 252) == float("inf")
    assert empyrical_support.omega_ratio([0.01, 0.02], 0.0, 0.0, 252) == float("inf")
    assert np.isnan(empyrical_support.omega_ratio([0.0, 0.0], 0.0, 0.0, 252))
    with pytest.raises(ValueError, match="n_lags"):
        inference._validate_lags(cast("Any", 1.5))
    assert np.isnan(inference._bartlett_hac_variance(np.array([]), 1))
    assert np.isnan(inference.sharpe_confidence_interval([0.01, 0.01]).sr_an)
    assert np.isnan(inference.deflated_sharpe_ratio([0.01, 0.01, 0.01], [0.1, 0.2]))
    with np.errstate(over="ignore"):
        normalized = risk.validate_sample_weight([1e308, 1e308], 2)
        assert normalized is not None
        assert np.isfinite(np.asarray(normalized)).all()
    assert rolling._check_min_periods(2, 3) == 2
    with pytest.raises(TypeError, match="min_periods"):
        rolling._check_min_periods(True, 3)  # noqa: FBT003
    with pytest.raises(TypeError, match="ddof"):
        rolling._check_ddof(True)  # noqa: FBT003
    assert (
        tables._weekly_values(
            np.array([]), np.array([], dtype="datetime64[ns]"), compounded=True
        ).size
        == 0
    )
