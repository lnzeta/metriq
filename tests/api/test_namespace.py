"""Lazy metrics namespace tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

import metriq as mq
from metriq.api import namespace

pytestmark = pytest.mark.unit


def _assert_mappings_equal(left: dict[str, float], right: dict[str, float]) -> None:
    """Compare metric mappings while treating NaN as equal."""
    assert left.keys() == right.keys()
    for key, value in left.items():
        np.testing.assert_allclose(value, right[key], equal_nan=True)


def test_namespace_is_lazy_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    prepared: mq.Prepared,
) -> None:
    """Attribute access computes one metric once and caches it."""
    calls: list[mq.Prepared] = []

    def counted(data: mq.Prepared) -> float:
        calls.append(data)
        return 0.25

    monkeypatch.setitem(namespace.METRIC_FUNCTIONS, "cagr", counted)
    metrics = mq.metrics(prepared)
    assert calls == []
    assert metrics.cagr == 0.25
    assert metrics["cagr"] == 0.25
    assert calls == [prepared]
    assert metrics.prepared is prepared


def test_namespace_mapping_interface(prepared: mq.Prepared) -> None:
    """The namespace behaves like a mapping of metric names to values."""
    metrics = mq.metrics(prepared)
    assert len(metrics) == len(mq.METRIC_NAMES)
    assert list(metrics) == list(mq.METRIC_NAMES)
    assert "cagr" in metrics
    assert metrics.cagr == metrics["cagr"]
    assert metrics.cagr == mq.cagr(prepared)
    assert metrics.volatility == mq.volatility(prepared)
    assert set(metrics.keys()) == set(mq.METRIC_NAMES)
    _assert_mappings_equal(dict(metrics.items()), prepared.metrics())
    assert "cagr" in dir(metrics)


def test_namespace_unknown_metric_errors(prepared: mq.Prepared) -> None:
    """Unknown names raise KeyError for items and AttributeError for attributes."""
    metrics = mq.metrics(prepared)
    with pytest.raises(KeyError, match="unknown metric 'nope'"):
        metrics["nope"]
    with pytest.raises(AttributeError, match="unknown metric 'nope'"):
        _ = metrics.nope
    with pytest.raises(AttributeError):
        _ = metrics._missing_private


def test_select_preserves_request_order(prepared: mq.Prepared) -> None:
    """Requested metric names are returned in request order."""
    names = ["sharpe", "cagr", "volatility"]
    selected = prepared.metrics(names=names)
    assert list(selected) == names
    assert selected["cagr"] == mq.cagr(prepared)
    assert prepared.metrics(names=[]) == {}


def test_select_all_and_mapping_equivalence(prepared: mq.Prepared) -> None:
    """Selecting all metrics equals the full metrics mapping."""
    _assert_mappings_equal(prepared.metrics(), prepared.metrics(names=list(mq.METRIC_NAMES)))
    _assert_mappings_equal(prepared.metrics(), dict(mq.metrics(prepared)))


def test_select_rejects_bad_names(prepared: mq.Prepared) -> None:
    """Strings, non-string entries, duplicates, and unknowns are rejected."""
    metrics = mq.metrics(prepared)
    with pytest.raises(TypeError, match="not a string"):
        metrics.select(cast("list[str]", "cagr"))
    with pytest.raises(TypeError, match="must be strings"):
        metrics.select(cast("list[str]", ["cagr", 5]))
    with pytest.raises(ValueError, match="duplicate metric name"):
        metrics.select(["cagr", "cagr"])
    with pytest.raises(KeyError, match="unknown metric"):
        metrics.select(["cagr", "nope"])


def test_namespaces_share_computed_values(
    monkeypatch: pytest.MonkeyPatch, prepared: mq.Prepared
) -> None:
    """Separate namespaces reuse values computed for the same prepared series."""
    seen: list[mq.Prepared] = []

    def counted(data: mq.Prepared) -> float:
        seen.append(data)
        return 0.75

    monkeypatch.setitem(namespace.METRIC_FUNCTIONS, "cagr", counted)
    first = mq.metrics(prepared)
    second = mq.metrics(prepared)
    assert first.cagr == 0.75
    assert second.cagr == 0.75
    assert prepared.metrics(names=["cagr"]) == {"cagr": 0.75}
    assert len(seen) == 1
    dates = np.arange(4).astype("datetime64[D]").astype("datetime64[ns]")
    other = mq.prepare([100.0, 101.0, 100.5, 102.0], dates=dates, kind="prices")
    assert mq.metrics(other).cagr == 0.75
    assert len(seen) == 2
