"""Generate the P0 vectorbt current-drawdown fixture.

Run with the project dev environment:
    uv run python tests/oracles/generate_p0_vectorbt.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import vectorbt as vbt


def _days(value: Any) -> float:
    """Return a Timedelta-like value in days."""
    total_seconds = getattr(value, "total_seconds", None)
    if callable(total_seconds):
        return float(total_seconds()) / 86_400.0
    return float(value)


def main() -> None:
    """Write the vectorbt active-drawdown fixture."""
    source = Path("tests/fixtures/oracles/p0_inputs.json")
    target = Path("tests/fixtures/oracles/p0_vectorbt.json")
    inputs = json.loads(source.read_text())
    cases = {}
    for name, case in inputs["cases"].items():
        returns = np.asarray(case["returns"], dtype=np.float64)
        prices = pd.Series(
            np.cumprod(1.0 + returns),
            index=pd.to_datetime(case["dates"]),
        )
        stats = vbt.Drawdowns.from_ts(prices).stats()
        cases[name] = {
            "active_drawdown": float(stats["Active Drawdown [%]"]) / 100.0,
            "active_duration_days": _days(stats["Active Duration"]),
            "active_recovery": float(stats["Active Recovery [%]"]) / 100.0,
            "active_recovery_duration_days": _days(stats["Active Recovery Duration"]),
        }
    payload = {
        "metadata": {
            "generated_by": "tests/oracles/generate_p0_vectorbt.py",
            "vectorbt_version": vbt.__version__,
        },
        "cases": cases,
    }
    target.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
