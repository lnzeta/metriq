"""Lazy metric result tests."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    import metriq as mq

metrics_module = importlib.import_module("metriq.api.metrics")

pytestmark = pytest.mark.unit


def test_result_is_lazy_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    prepared: mq.Metrics,
) -> None:
    """Attribute access computes one metric once and caches it."""
    calls: list[mq.Metrics] = []

    def counted(data: mq.Metrics) -> float:
        calls.append(data)
        return 0.25

    monkeypatch.setitem(metrics_module.METRIC_FUNCTIONS, "cagr", counted)
    result = prepared.compute()
    assert calls == []
    assert result.cagr == 0.25
    assert result.cagr == 0.25
    assert calls == [prepared]


def test_result_eager_and_to_dict(prepared: mq.Metrics) -> None:
    """Eager computation fills every zero-argument metric."""
    eager = prepared.compute(eager=True)
    values = eager.to_dict()
    assert set(values) == set(metrics_module.METRIC_NAMES)
    assert eager.cagr == pytest.approx(values["cagr"])
    assert eager.sharpe == pytest.approx(values["sharpe"])


def test_result_unknown_metric_errors(prepared: mq.Metrics) -> None:
    """Unknown names raise AttributeError; private names stay inaccessible."""
    result = prepared.compute()
    with pytest.raises(AttributeError, match="unknown metric 'nope'"):
        _ = result.nope
    with pytest.raises(AttributeError):
        _ = result._missing_private


def test_results_share_the_method_cache(prepared: mq.Metrics) -> None:
    """Methods and results reuse the same computed values."""
    value = prepared.sharpe()
    assert prepared.compute().sharpe == value
    assert prepared.compute(eager=True).to_dict()["sharpe"] == value


def test_result_dir_lists_metrics(prepared: mq.Metrics) -> None:
    """Metric names appear in interactive completion."""
    result = prepared.compute()
    assert "cagr" in dir(result)
    assert "sharpe" in dir(result)


def test_data_views_share_prepared_arrays(prepared: mq.Metrics) -> None:
    """Data views expose the validated arrays without copying."""
    assert np.shares_memory(prepared.prices(), prepared.values)
    assert prepared.returns().shape == prepared.values.shape
    assert prepared.dates.shape == prepared.values.shape
    assert prepared.kind in {"prices", "returns"}
    assert prepared.n_obs == len(prepared)
    excess = prepared.excess_returns()
    assert excess.shape == prepared.returns().shape
    assert prepared.excess_returns() is excess
