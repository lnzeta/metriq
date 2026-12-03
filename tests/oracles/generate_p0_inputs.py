"""Generate the deterministic P0 oracle inputs.

Run with the project dev environment:
    uv run python tests/oracles/generate_p0_inputs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _dates(n_obs: int, start: str = "2020-01-01") -> list[str]:
    """Return consecutive calendar dates as ISO strings."""
    return [str(np.datetime64(start, "D") + np.timedelta64(index, "D")) for index in range(n_obs)]


def main() -> None:
    """Write the deterministic P0 input fixture."""
    rng = np.random.default_rng(20241204)
    cases = {}

    n_obs = 300
    cases["mixed"] = {
        "dates": _dates(n_obs),
        "returns": rng.normal(0.0005, 0.01, n_obs).tolist(),
        "benchmark": rng.normal(0.0003, 0.008, n_obs).tolist(),
    }

    n_obs = 120
    cases["up"] = {
        "dates": _dates(n_obs),
        "returns": rng.normal(0.001, 0.008, n_obs).tolist(),
        "benchmark": rng.normal(0.0008, 0.006, n_obs).tolist(),
    }

    n_obs = 120
    cases["down"] = {
        "dates": _dates(n_obs),
        "returns": rng.normal(-0.001, 0.008, n_obs).tolist(),
        "benchmark": rng.normal(-0.0008, 0.006, n_obs).tolist(),
    }

    n_obs = 160
    returns = np.concatenate(
        [
            np.full(50, 0.002),
            np.full(40, -0.01),
            np.full(40, 0.005),
            np.full(30, -0.004),
        ]
    )
    benchmark = np.concatenate(
        [
            np.full(50, 0.0015),
            np.full(40, -0.006),
            np.full(40, 0.003),
            np.full(30, -0.002),
        ]
    )
    cases["drawdown"] = {
        "dates": _dates(n_obs),
        "returns": returns.tolist(),
        "benchmark": benchmark.tolist(),
    }

    n_obs = 12
    cases["short"] = {
        "dates": _dates(n_obs),
        "returns": rng.normal(0.0005, 0.01, n_obs).tolist(),
        "benchmark": rng.normal(0.0003, 0.008, n_obs).tolist(),
    }

    payload = {
        "generated_by": "tests/oracles/generate_p0_inputs.py",
        "seed": 20241204,
        "cases": cases,
    }
    Path("tests/fixtures/oracles/p0_inputs.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
