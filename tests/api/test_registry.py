"""Registry and public-surface contracts for scalar metrics."""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

import metriq as mq
from metriq.api.registry import (
    ADAPTER_ONLY_CORE_METRICS,
    INTERNAL_CORE_METRICS,
    METRIC_SPECS,
    PUBLIC_CORE_METRICS,
)
from metriq.core import benchmark as core_benchmark
from metriq.core import drawdown as core_drawdown
from metriq.core import inference as core_inference
from metriq.core import metrics as core_metrics
from metriq.core import rolling as core_rolling

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

metrics_module = importlib.import_module("metriq.api.metrics")

pytestmark = pytest.mark.unit

_CORE_MODULES: tuple[ModuleType, ...] = (
    core_metrics,
    core_benchmark,
    core_drawdown,
    core_rolling,
    core_inference,
)

_ADAPTER_ROOT = Path(__file__).parents[2] / "src" / "metriq" / "adapters"


def _discovered_core_metrics() -> set[str]:
    """Return every non-private function defined by the core modules."""
    return {
        name
        for module in _CORE_MODULES
        for name, value in vars(module).items()
        if (
            inspect.isfunction(value)
            and value.__module__ == module.__name__
            and not name.startswith("_")
        )
    }


def _adapter_core_calls() -> set[str]:
    """Return core function names referenced through adapter module aliases."""
    aliases = {
        "core_metrics": core_metrics.__name__,
        "core_benchmark": core_benchmark.__name__,
        "core_drawdown": core_drawdown.__name__,
        "core_rolling": core_rolling.__name__,
    }
    discovered = _discovered_core_metrics()
    used: set[str] = set()
    for path in _ADAPTER_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in aliases
                and node.attr in discovered
            ):
                used.add(node.attr)
    return used


def test_registry_names_are_unique() -> None:
    """Metric names cannot repeat."""
    names = [spec.name for spec in METRIC_SPECS]
    assert len(names) == len(set(names))


def test_registry_matches_metric_methods() -> None:
    """Every registered metric is a method of the public object."""
    assert tuple(spec.name for spec in METRIC_SPECS) == metrics_module.METRIC_NAMES
    assert set(metrics_module.METRIC_FUNCTIONS) == set(metrics_module.METRIC_NAMES)
    for spec in METRIC_SPECS:
        assert callable(getattr(mq.Metrics, spec.name)), spec.name


def test_registry_methods_are_documented() -> None:
    """Every registered metric method has a docstring."""
    for spec in METRIC_SPECS:
        assert inspect.getdoc(getattr(mq.Metrics, spec.name)), spec.name


def test_factory_is_the_public_constructor() -> None:
    """Only the factory builds metric objects."""
    assert callable(mq.metrics)
    constructor = cast("Callable[..., object]", mq.Metrics)
    with pytest.raises(TypeError):
        constructor([1.0, 2.0], [1, 2], "prices")


def test_every_core_metric_is_classified() -> None:
    """Every core metric is public, adapter-only, or explicitly internal."""
    discovered = _discovered_core_metrics()
    classified = PUBLIC_CORE_METRICS | set(ADAPTER_ONLY_CORE_METRICS) | set(INTERNAL_CORE_METRICS)
    assert discovered == classified
    assert not (PUBLIC_CORE_METRICS & set(ADAPTER_ONLY_CORE_METRICS))
    assert not (PUBLIC_CORE_METRICS & set(INTERNAL_CORE_METRICS))
    assert not (set(ADAPTER_ONLY_CORE_METRICS) & set(INTERNAL_CORE_METRICS))


def test_adapter_core_calls_are_public_or_adapter_only() -> None:
    """Adapters cannot silently use an unclassified core metric."""
    allowed = PUBLIC_CORE_METRICS | set(ADAPTER_ONLY_CORE_METRICS)
    assert _adapter_core_calls() <= allowed


def test_generated_docs_cover_scalar_metrics() -> None:
    """The generated metric reference mentions every scalar metric."""
    docs = Path(__file__).parents[2] / "docs" / "metrics.md"
    text = docs.read_text()
    for name in metrics_module.METRIC_NAMES:
        assert f"`{name}`" in text
