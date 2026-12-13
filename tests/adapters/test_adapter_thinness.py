"""Thin-boundary enforcement for the core, official API, and adapters.

These checks are intentionally structural: they fail when a module starts
importing an optional or upstream package at import time, when an adapter
starts carrying arithmetic or resampling/cache/drawdown logic, or when an
adapter grows beyond its line budget.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import metriq

pytestmark = pytest.mark.unit

_PACKAGE_ROOT = Path(metriq.__file__).parent
_ADAPTER_ROOT = _PACKAGE_ROOT / "adapters"

_UPSTREAM = ("ffn", "quantstats")
_BOUNDARY_PACKAGES = (
    "metriq.adapters",
    "pandas",
    "ffn",
    "quantstats",
    "scipy",
    "matplotlib",
    "yfinance",
    "sklearn",
    "tabulate",
)
_ARITHMETIC = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
)
_FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "resample",
        "asfreq",
        "pct_change",
        "cumprod",
        "cummax",
        "expanding",
        "rolling",
        "ewm",
        "diff",
        "shift",
        "interpolate",
        "quantile",
        "std",
        "mean",
        "prod",
        "cumsum",
    }
)
_FORBIDDEN_NUMPY = frozenset(
    {"mean", "std", "var", "prod", "cumsum", "cumprod", "quantile", "sum", "max", "min"}
)
_CACHE_MODULES = frozenset({"functools", "cachetools"})
_DRAWDOWN_FUNCTIONS = frozenset(
    {
        "_calculate_growth_and_drawdown",
        "_details",
        "_drawdown_details",
        "_drawdown_rows",
        "calc_max_drawdown",
        "drawdown_details",
        "max_drawdown",
        "to_drawdown_series",
    }
)

# Budgets come from the current adapter sizes (ffn/core.py 1155 lines,
# quantstats/core.py 1135) with limited headroom for small compatibility
# fixes.  Every adapter module must have an entry so new files cannot bypass
# the check.
_LINE_BUDGETS = {
    "adapters/__init__.py": 20,
    "adapters/empyrical/__init__.py": 160,
    "adapters/empyrical/_gpd_legacy.py": 80,
    "adapters/empyrical/periods.py": 40,
    "adapters/empyrical/stats.py": 950,
    "adapters/ffn/__init__.py": 60,
    "adapters/ffn/core.py": 1200,
    "adapters/pyfolio/__init__.py": 110,
    "adapters/pyfolio/timeseries.py": 520,
    "adapters/quantstats/__init__.py": 40,
    "adapters/quantstats/core.py": 1200,
    "adapters/quantstats/reports.py": 100,
    "adapters/quantstats/stats.py": 1100,
}

_CHECK_OFFICIAL = """\
import sys

import metriq

assert "metriq.adapters" not in sys.modules
for name in sys.modules:
    assert name != "pandas" and not name.startswith("pandas."), name
    assert name not in {"ffn", "quantstats"}, name
"""

_CHECK_ADAPTERS = """\
import sys

import metriq.adapters.empyrical
import metriq.adapters.ffn
import metriq.adapters.pyfolio
import metriq.adapters.quantstats

for name in sys.modules:
    assert name != "ffn" and not name.startswith("ffn."), name
    assert name != "quantstats" and not name.startswith("quantstats."), name
    assert name != "empyrical" and not name.startswith("empyrical."), name
    assert name != "pyfolio" and not name.startswith("pyfolio."), name
assert "pandas" in sys.modules
"""


def _package_modules(directory: Path) -> list[Path]:
    """Return the Python files directly inside a package directory."""
    return sorted(directory.glob("*.py"))


def _module_imports(tree: ast.Module, *, top_level: bool) -> list[str]:
    """Return imported module names, optionally from module statements only."""
    nodes: list[ast.AST] = list(tree.body) if top_level else list(ast.walk(tree))
    modules: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.append(node.module)
    return modules


def _is_boundary_import(module: str) -> bool:
    """Return whether an import targets an adapter or optional/upstream stack."""
    return any(module == name or module.startswith(f"{name}.") for name in _BOUNDARY_PACKAGES)


def _module_root(module: str) -> str:
    """Return the top-level package of an import."""
    return module.split(".", maxsplit=1)[0]


def test_core_and_official_modules_do_not_import_boundary_packages_at_module_level() -> None:
    """Core and official modules may only import numpy/metriq/stdlib eagerly."""
    paths = [
        *_package_modules(_PACKAGE_ROOT / "core"),
        *_package_modules(_PACKAGE_ROOT / "api"),
        _PACKAGE_ROOT / "__init__.py",
    ]
    for path in paths:
        tree = ast.parse(path.read_text())
        for module in _module_imports(tree, top_level=True):
            assert not _is_boundary_import(module), (path, module)


def test_core_never_imports_optional_or_adapter_packages_anywhere() -> None:
    """The numpy-only engine has no pandas or upstream import even lazily."""
    for path in _package_modules(_PACKAGE_ROOT / "core"):
        tree = ast.parse(path.read_text())
        for module in _module_imports(tree, top_level=False):
            assert not _is_boundary_import(module), (path, module)


def test_official_api_never_imports_adapters_or_upstream() -> None:
    """The official API never imports adapters or their upstream oracles."""
    paths = [*_package_modules(_PACKAGE_ROOT / "api"), _PACKAGE_ROOT / "__init__.py"]
    for path in paths:
        tree = ast.parse(path.read_text())
        for module in _module_imports(tree, top_level=False):
            assert not module.startswith("metriq.adapters"), (path, module)
            assert _module_root(module) not in _UPSTREAM, (path, module)


def test_pandas_is_only_imported_lazily_by_prepare() -> None:
    """Official pandas use stays inside the prepare boundary."""
    for path in _package_modules(_PACKAGE_ROOT / "api"):
        tree = ast.parse(path.read_text())
        for module in _module_imports(tree, top_level=True):
            assert _module_root(module) != "pandas", path
        nested = _module_imports(tree, top_level=False)
        if any(_module_root(module) == "pandas" for module in nested):
            assert path.name == "metrics.py", path


def test_official_import_runtime_boundary() -> None:
    """A fresh interpreter importing metriq loads no boundary package."""
    subprocess.run(
        [sys.executable, "-c", _CHECK_OFFICIAL],
        check=True,
        capture_output=True,
        text=True,
    )


def test_adapter_import_runtime_boundary() -> None:
    """Both adapters load pandas but never their upstream oracle."""
    subprocess.run(
        [sys.executable, "-c", _CHECK_ADAPTERS],
        check=True,
        capture_output=True,
        text=True,
    )


def test_adapters_are_formula_and_container_free() -> None:
    """Adapters contain no arithmetic, resampling, caches, or drawdown loops."""
    for directory in ("empyrical", "ffn", "pyfolio", "quantstats"):
        for path in _package_modules(_ADAPTER_ROOT / directory):
            _assert_thin_module(path)


def _assert_no_formula(node: ast.AST, path: Path) -> None:
    """Reject arithmetic, resampling reductions, and drawdown-scanning loops."""
    assert not (isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC)), (
        path,
        node.lineno,
    )
    assert not isinstance(node, ast.AugAssign), (path, node.lineno)
    assert not isinstance(node, ast.While), (path, node.lineno)
    if isinstance(node, ast.Attribute):
        assert node.attr not in _FORBIDDEN_ATTRIBUTES, (path, node.lineno, node.attr)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        owner = node.func.value
        if isinstance(owner, ast.Name) and owner.id == "np":
            assert node.func.attr not in _FORBIDDEN_NUMPY, (path, node.lineno)


def _imported_modules(node: ast.Import | ast.ImportFrom) -> list[str]:
    """Return the module names referenced by one import statement."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    return [node.module] if node.module else []


def _assert_no_forbidden_import(node: ast.Import | ast.ImportFrom, path: Path) -> None:
    """Reject cache modules and upstream oracle imports in an adapter."""
    for module in _imported_modules(node):
        assert _module_root(module) not in _CACHE_MODULES, (path, node.lineno)
        assert _module_root(module) not in _UPSTREAM, (path, node.lineno)


def _assert_no_drawdown_loop(node: ast.AST, path: Path) -> None:
    """Reject explicit loops inside drawdown-series and episode helpers."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    if node.name not in _DRAWDOWN_FUNCTIONS:
        return
    assert not any(isinstance(child, (ast.For, ast.While)) for child in ast.walk(node)), (
        path,
        node.name,
    )


def _assert_thin_module(path: Path) -> None:
    """Assert one adapter module stays declarative and formula-free."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        _assert_no_formula(node, path)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _assert_no_forbidden_import(node, path)
        _assert_no_drawdown_loop(node, path)


def test_adapter_files_have_line_budgets() -> None:
    """Every adapter module stays inside a per-file line budget."""
    actual = {str(path.relative_to(_PACKAGE_ROOT)) for path in _ADAPTER_ROOT.rglob("*.py")}
    assert actual == set(_LINE_BUDGETS)
    for relative, budget in _LINE_BUDGETS.items():
        lines = len((_PACKAGE_ROOT / relative).read_text().splitlines())
        assert lines <= budget, f"{relative}: {lines} lines exceeds budget {budget}"
