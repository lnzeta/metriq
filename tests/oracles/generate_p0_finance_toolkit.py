"""Generate the P0 Finance Toolkit fixtures.

Run with the project dev environment:
    uv run python tests/oracles/generate_p0_finance_toolkit.py
"""

from __future__ import annotations

import json
import math
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from financetoolkit.performance import performance_model
from financetoolkit.risk.drawdown import drawdown_model

ANNUALIZATION = 252.0


def _m2_cases(inputs: dict[str, Any]) -> dict[str, Any]:
    """Return mean-return population-variance M2 cases."""
    cases = {}
    for name, case in inputs["cases"].items():
        returns = np.asarray(case["returns"], dtype=np.float64)
        benchmark = np.asarray(case["benchmark"], dtype=np.float64)
        strategy_return = float(np.mean(returns) * ANNUALIZATION)
        reference_return = float(np.mean(benchmark) * ANNUALIZATION)
        strategy_std = float(np.std(returns, ddof=0) * math.sqrt(ANNUALIZATION))
        reference_std = float(np.std(benchmark, ddof=0) * math.sqrt(ANNUALIZATION))
        value = performance_model.get_m2_ratio(
            strategy_return,
            0.0,
            strategy_std,
            reference_std,
        )
        cases[name] = {
            "m_squared_mean_population": float(value),
            "strategy_return": strategy_return,
            "reference_return": reference_return,
            "strategy_std": strategy_std,
            "reference_std": reference_std,
        }
    return cases


def _drawdown_cases(inputs: dict[str, Any]) -> dict[str, Any]:
    """Return Finance Toolkit drawdown statistics cases."""
    cases = {}
    for name, case in inputs["cases"].items():
        series = pd.Series(
            np.asarray(case["returns"], dtype=np.float64),
            index=pd.to_datetime(case["dates"]),
        )
        frame = drawdown_model.get_drawdown_statistics(series.to_frame("x")).T
        cases[name] = {
            key: None if pd.isna(value) else float(value)
            for key, value in frame["x"].to_dict().items()
        }
    return cases


def main() -> None:
    """Write the Finance Toolkit fixtures."""
    source = Path("tests/fixtures/oracles/p0_inputs.json")
    inputs = json.loads(source.read_text())
    metadata = {
        "generated_by": "tests/oracles/generate_p0_finance_toolkit.py",
        "financetoolkit_version": version("financetoolkit"),
        "annualization": ANNUALIZATION,
        "return_basis": "mean",
        "variance": "population",
    }
    Path("tests/fixtures/oracles/p0_finance_toolkit.json").write_text(
        json.dumps({"metadata": metadata, "cases": _m2_cases(inputs)}, indent=2)
    )
    Path("tests/fixtures/oracles/p0_finance_toolkit_drawdown.json").write_text(
        json.dumps(
            {
                "metadata": {**metadata, "statistic": "get_drawdown_statistics"},
                "cases": _drawdown_cases(inputs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
