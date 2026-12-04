"""P0 oracle comparisons against PerformanceAnalytics, Finance Toolkit, and vectorbt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import metriq as mq

pytestmark = pytest.mark.integration

_FIXTURES = Path(__file__).parents[1] / "fixtures" / "oracles"


def _load(name: str) -> dict[str, Any]:
    """Load one oracle fixture."""
    return json.loads((_FIXTURES / name).read_text())


def _case(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dates, strategy returns, and benchmark returns for one case."""
    payload = _load("p0_inputs.json")
    case = payload["cases"][name]
    dates = np.asarray(case["dates"], dtype="datetime64[D]").astype("datetime64[ns]")
    returns = np.asarray(case["returns"], dtype=np.float64)
    benchmark = np.asarray(case["benchmark"], dtype=np.float64)
    return dates, returns, benchmark


def _prepared(name: str) -> tuple[mq.Metrics, mq.Metrics]:
    """Return prepared strategy and benchmark series for one case."""
    dates, returns, benchmark = _case(name)
    return (
        mq.metrics(returns, dates=dates, kind="returns"),
        mq.metrics(benchmark, dates=dates, kind="returns"),
    )


@pytest.mark.parametrize("name", ["mixed", "up", "down", "drawdown", "short"])
def test_performanceanalytics_benchmark_fixtures(name: str) -> None:
    """Compare P0 benchmark metrics with direct PA outputs."""
    expected = _load("p0_performanceanalytics.json")["cases"][name]
    prepared, benchmark = _prepared(name)

    assert prepared.compare(benchmark).tracking_error() == pytest.approx(
        expected["tracking_error"], rel=1e-10, abs=1e-12
    )
    assert prepared.compare(benchmark).active_premium(basis="arithmetic") == pytest.approx(
        expected["active_premium_arithmetic"], rel=1e-10, abs=1e-12
    )
    assert prepared.compare(benchmark).m_squared() == pytest.approx(
        expected["m_squared_cagr_population"], rel=1e-10, abs=1e-12
    )
    assert prepared.compare(benchmark).m_squared(excess=True) == pytest.approx(
        expected["m_squared_excess_geometric"], rel=1e-10, abs=1e-12
    )
    assert prepared.compare(benchmark).m_squared(excess=True, basis="arithmetic") == pytest.approx(
        expected["m_squared_excess_arithmetic"], rel=1e-10, abs=1e-12
    )
    assert prepared.compare(benchmark).m_squared(sortino=True) == pytest.approx(
        expected["m_squared_sortino_cagr"], rel=1e-10, abs=1e-12
    )
    assert prepared.compare(benchmark).m_squared(sortino=True, rf=0.05) == pytest.approx(
        expected["m_squared_sortino_rf"], rel=1e-10, abs=1e-12
    )

    trl = prepared.minimum_track_record_length(
        include_skewness=False,
        include_kurtosis=False,
    )
    pa_trl = expected["minimum_track_record_length_ignored_moments"]
    if pa_trl is None:
        assert np.isnan(trl.observations)
    else:
        assert trl.observations == pytest.approx(pa_trl, rel=1e-10, abs=1e-12)
        assert trl.years == pytest.approx(pa_trl / prepared.annualization, rel=1e-10)


@pytest.mark.parametrize("name", ["mixed", "up", "down", "drawdown", "short"])
def test_finance_toolkit_m2_fixture(name: str) -> None:
    """Compare mean-return sample-variance M2 with Finance Toolkit."""
    expected = _load("p0_finance_toolkit.json")["cases"][name]
    prepared, benchmark = _prepared(name)
    assert prepared.compare(benchmark).m_squared(
        return_basis="mean",
    ) == pytest.approx(expected["m_squared_mean_population"], rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("name", ["mixed", "up", "down", "drawdown", "short"])
def test_vectorbt_current_drawdown_fixture(name: str) -> None:
    """Compare current drawdown state with vectorbt."""
    expected = _load("p0_vectorbt.json")["cases"][name]
    prepared, _ = _prepared(name)
    duration = prepared.drawdown().duration()
    assert duration is not None
    assert abs(duration.depth) == pytest.approx(expected["active_drawdown"], rel=1e-10, abs=1e-12)
    assert duration.duration_days == pytest.approx(
        expected["active_duration_days"], rel=1e-10, abs=1e-12
    )
    assert duration.recovery_fraction == pytest.approx(
        expected["active_recovery"], rel=1e-10, abs=1e-12
    )


@pytest.mark.parametrize("name", ["mixed", "up", "drawdown"])
def test_finance_toolkit_drawdown_aggregates(name: str) -> None:
    """Compare recovered drawdown duration averages with Finance Toolkit."""
    expected = _load("p0_finance_toolkit_drawdown.json")["cases"][name]
    prepared, _ = _prepared(name)
    drawdown = prepared.drawdown()
    assert drawdown.avg_time_to_trough_days() == pytest.approx(
        expected["Average To Trough"], rel=1e-10, abs=1e-12
    )
    if expected["Average To Recovery"] is None:
        assert np.isnan(drawdown.avg_recovery_days())
        assert np.isnan(drawdown.avg_underwater_days())
    else:
        assert drawdown.avg_recovery_days() == pytest.approx(
            expected["Average To Recovery"], rel=1e-10, abs=1e-12
        )
        assert drawdown.avg_underwater_days() == pytest.approx(
            expected["Average Length (Days)"], rel=1e-10, abs=1e-12
        )
