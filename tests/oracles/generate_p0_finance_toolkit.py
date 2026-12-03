"""Generate the P0 Finance Toolkit M-squared fixture.

Run with the project dev environment:
    uv run python tests/oracles/generate_p0_finance_toolkit.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from financetoolkit.performance import performance_model

ANNUALIZATION = 252.0


def main() -> None:
    """Write the Finance Toolkit M-squared mean/sample fixture."""
    source = Path("tests/fixtures/oracles/p0_inputs.json")
    target = Path("tests/fixtures/oracles/p0_finance_toolkit.json")
    inputs = json.loads(source.read_text())
    cases = {}
    for name, case in inputs["cases"].items():
        returns = np.asarray(case["returns"], dtype=np.float64)
        benchmark = np.asarray(case["benchmark"], dtype=np.float64)
        strategy_return = float(np.mean(returns) * ANNUALIZATION)
        reference_return = float(np.mean(benchmark) * ANNUALIZATION)
        strategy_std = float(np.std(returns, ddof=1) * math.sqrt(ANNUALIZATION))
        reference_std = float(np.std(benchmark, ddof=1) * math.sqrt(ANNUALIZATION))
        value = performance_model.get_m2_ratio(
            strategy_return,
            0.0,
            strategy_std,
            reference_std,
        )
        cases[name] = {
            "m_squared_mean_sample": float(value),
            "strategy_return": strategy_return,
            "reference_return": reference_return,
            "strategy_std": strategy_std,
            "reference_std": reference_std,
        }
    payload = {
        "metadata": {
            "generated_by": "tests/oracles/generate_p0_finance_toolkit.py",
            "annualization": ANNUALIZATION,
            "return_basis": "mean",
            "ddof": 1,
        },
        "cases": cases,
    }
    target.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
