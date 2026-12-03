"""Registry and public-surface contracts for scalar metrics."""

from __future__ import annotations

import inspect

import pytest

import metriq as fs
from metriq.api import namespace
from metriq.api.registry import METRIC_SPECS

pytestmark = pytest.mark.unit


def test_registry_names_are_unique() -> None:
    """Metric names cannot repeat."""
    names = [spec.name for spec in METRIC_SPECS]
    assert len(names) == len(set(names))


def test_registry_matches_namespace() -> None:
    """The lazy namespace is generated directly from the registry."""
    assert tuple(spec.name for spec in METRIC_SPECS) == fs.METRIC_NAMES
    assert set(namespace.METRIC_FUNCTIONS) == set(fs.METRIC_NAMES)


def test_registry_names_are_public_functions() -> None:
    """Every registered metric has a top-level callable."""
    for spec in METRIC_SPECS:
        assert callable(getattr(fs, spec.name))


def test_registry_names_have_prepared_methods() -> None:
    """Every registered metric has a Prepared convenience method."""
    for spec in METRIC_SPECS:
        method = getattr(fs.Prepared, spec.name, None)
        assert callable(method), spec.name


def test_registry_functions_are_documented() -> None:
    """Every top-level public function has a docstring."""
    for spec in METRIC_SPECS:
        function = getattr(fs, spec.name)
        assert inspect.getdoc(function), spec.name
