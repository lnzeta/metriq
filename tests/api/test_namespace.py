"""Lazy metrics namespace tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

import metriq as fs
from metriq.api import namespace

pytestmark = pytest.mark.unit


def _assert_mappings_equal(left: dict[str, float], right: dict[str, float]) -> None:
    """Compare metric mappings while treating NaN as equal."""
    assert left.keys() == right.keys()
    for key, value in left.items():
        np.testing.assert_allclose(value, right[key], equal_nan=True)


def test_namespace_is_lazy_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    prepared: fs.Prepared,
) -> None:
    """Attribute access computes one metric once and caches it."""
    calls: list[fs.Prepared] = []

    def counted(data: fs.Prepared) -> float:
        calls.append(data)
        return 0.25

    monkeypatch.setitem(namespace.METRIC_FUNCTIONS, "cagr", counted)
    metrics = fs.metrics(prepared)
    assert calls == []
    assert metrics.cagr == 0.25
    assert metrics["cagr"] == 0.25
    assert calls == [prepared]
    assert metrics.prepared is prepared


def test_namespace_mapping_interface(prepared: fs.Prepared) -> None:
    """The namespace behaves like a mapping of metric names to values."""
    metrics = fs.metrics(prepared)
    assert len(metrics) == len(fs.METRIC_NAMES)
    assert list(metrics) == list(fs.METRIC_NAMES)
    assert "cagr" in metrics
    assert metrics.cagr == metrics["cagr"]
    assert metrics.cagr == fs.cagr(prepared)
    assert metrics.volatility == fs.volatility(prepared)
    assert set(metrics.keys()) == set(fs.METRIC_NAMES)
    _assert_mappings_equal(dict(metrics.items()), prepared.metrics())
    assert "cagr" in dir(metrics)


def test_namespace_unknown_metric_errors(prepared: fs.Prepared) -> None:
    """Unknown names raise KeyError for items and AttributeError for attributes."""
    metrics = fs.metrics(prepared)
    with pytest.raises(KeyError, match="unknown metric 'nope'"):
        metrics["nope"]
    with pytest.raises(AttributeError, match="unknown metric 'nope'"):
        _ = metrics.nope
    with pytest.raises(AttributeError):
        _ = metrics._missing_private


def test_select_preserves_request_order(prepared: fs.Prepared) -> None:
    """Requested metric names are returned in request order."""
    names = ["sharpe", "cagr", "volatility"]
    selected = prepared.metrics(names=names)
    assert list(selected) == names
    assert selected["cagr"] == fs.cagr(prepared)
    assert prepared.metrics(names=[]) == {}


def test_select_all_and_mapping_equivalence(prepared: fs.Prepared) -> None:
    """Selecting all metrics equals the full metrics mapping."""
    _assert_mappings_equal(prepared.metrics(), prepared.metrics(names=list(fs.METRIC_NAMES)))
    _assert_mappings_equal(prepared.metrics(), dict(fs.metrics(prepared)))


def test_select_rejects_bad_names(prepared: fs.Prepared) -> None:
    """Strings, non-string entries, duplicates, and unknowns are rejected."""
    metrics = fs.metrics(prepared)
    with pytest.raises(TypeError, match="not a string"):
        metrics.select(cast("list[str]", "cagr"))
    with pytest.raises(TypeError, match="must be strings"):
        metrics.select(cast("list[str]", ["cagr", 5]))
    with pytest.raises(ValueError, match="duplicate metric name"):
        metrics.select(["cagr", "cagr"])
    with pytest.raises(KeyError, match="unknown metric"):
        metrics.select(["cagr", "nope"])
