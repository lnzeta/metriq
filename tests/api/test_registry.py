"""Registry and public-surface contracts for scalar metrics."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import metriq as mq
from metriq.api import namespace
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
    from types import ModuleType

pytestmark = pytest.mark.unit

_CORE_MODULES: tuple[ModuleType, ...] = (
    core_metrics,
    core_benchmark,
    core_drawdown,
    core_rolling,
    core_inference,
)

_ADAPTER_ROOT = Path(__file__).parents[2] / "src" / "metriq" / "adapters"

_EXPECTED_METRIC_NAMES: tuple[str, ...] = (
    "cagr",
    "mean",
    "volatility",
    "sharpe",
    "sortino",
    "calmar",
    "max_drawdown",
    "total_return",
    "skew",
    "kurtosis",
    "best",
    "worst",
    "win_rate",
    "profit_factor",
    "var",
    "cvar",
    "downside_risk",
    "stability",
    "evar",
    "edar",
    "dar",
    "cdar",
    "gini",
    "mad",
    "entropic_risk",
    "first_lower_partial_moment",
    "fourth_lower_partial_moment",
    "probabilistic_sharpe_ratio",
    "adjusted_sortino",
    "omega",
    "gain_to_pain_ratio",
    "avg_up_return",
    "avg_down_return",
    "avg_win_return",
    "avg_loss_return",
    "payoff_ratio",
    "win_loss_ratio",
    "tail_ratio",
    "outlier_win_ratio",
    "outlier_loss_ratio",
    "common_sense_ratio",
    "cpc_index",
    "recovery_factor",
    "ulcer_index",
    "serenity_index",
    "expected_return",
    "profit_ratio",
    "risk_return_ratio",
    "ulcer_performance_index",
    "risk_adjusted_return",
    "kelly_criterion",
    "risk_of_ruin",
    "consecutive_wins",
    "consecutive_losses",
    "autocorr_penalty",
    "window_return",
    "window_cagr",
    "anchored_cagr",
    "twelve_month_win_rate",
    "positive_share",
    "exposure",
    "avg_nonzero_return",
    "win_year_rate",
)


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


def test_registry_matches_namespace() -> None:
    """The lazy namespace is generated directly from the registry."""
    assert tuple(spec.name for spec in METRIC_SPECS) == mq.METRIC_NAMES
    assert set(namespace.METRIC_FUNCTIONS) == set(mq.METRIC_NAMES)


def test_registry_names_are_public_functions() -> None:
    """Every registered metric has a top-level callable."""
    for spec in METRIC_SPECS:
        assert callable(getattr(mq, spec.name))


def test_registry_names_have_prepared_methods() -> None:
    """Every registered metric has a Prepared convenience method."""
    for spec in METRIC_SPECS:
        method = getattr(mq.Prepared, spec.name, None)
        assert callable(method), spec.name


def test_registry_functions_are_documented() -> None:
    """Every top-level public function has a docstring."""
    for spec in METRIC_SPECS:
        function = getattr(mq, spec.name)
        assert inspect.getdoc(function), spec.name


def test_metric_names_snapshot() -> None:
    """The default lazy namespace is a deliberate public contract."""
    assert mq.METRIC_NAMES == _EXPECTED_METRIC_NAMES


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
    for name in mq.METRIC_NAMES:
        assert f"`{name}`" in text
