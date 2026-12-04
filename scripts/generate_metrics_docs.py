"""Generate the public metric reference from the API registry."""

from __future__ import annotations

import inspect
from pathlib import Path

import metriq as mq
from metriq.api.registry import METRIC_SPECS

_OUTPUT = Path(__file__).parents[1] / "docs" / "metrics.md"


def _scalar_table() -> list[str]:
    """Return the scalar metric markdown table."""
    lines = ["| Metric | Short-sample result |", "|---|---|"]
    lines.extend(f"| `{spec.name}` | {spec.short_sample} |" for spec in METRIC_SPECS)
    return lines


def _method_names(cls: type, prefix: str = "") -> list[str]:
    """Return public method names declared on a class."""
    return sorted(
        name
        for name, value in inspect.getmembers(cls)
        if inspect.isfunction(value) and not name.startswith("_") and name.startswith(prefix)
    )


def main() -> None:
    """Write docs/metrics.md."""
    lines = [
        "# Metrics",
        "",
        "Generated from `metriq.api.registry`; do not edit by hand.",
        "",
        "Scalar metrics are methods of the object returned by `metriq.metrics(...)`.",
        "",
        "## Scalar metrics",
        "",
        *_scalar_table(),
        "",
        "## Benchmark metrics",
        "",
        "Available through `metrics.compare(benchmark)`.",
        "",
        *[f"- `{name}`" for name in _method_names(mq.BenchmarkMetrics)],
        "",
        "## Rolling metrics",
        "",
        *[f"- `{name}`" for name in _method_names(mq.Metrics, "rolling_")],
        "",
        "## Drawdown metrics",
        "",
        *[f"- `{name}`" for name in _method_names(mq.Drawdown)],
        "",
        "## Inference",
        "",
        *[
            f"- `{name}`"
            for name in (
                "minimum_track_record_length",
                "sharpe_confidence_interval",
                "deflated_sharpe_ratio",
                "expected_max_sharpe_ratio",
                "sharpe_difference_test",
                "MinimumTrackRecordLength",
                "SharpeConfidenceInterval",
                "SharpeDifferenceTest",
            )
        ],
        "",
    ]
    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
