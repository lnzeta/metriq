"""Generate the public metric reference from the API registry."""

from __future__ import annotations

import inspect
from pathlib import Path

import metriq as fs
from metriq.api.registry import METRIC_SPECS

_OUTPUT = Path(__file__).parents[1] / "docs" / "metrics.md"


def _scalar_table() -> list[str]:
    """Return the scalar metric markdown table."""
    lines = ["| Metric | Short-sample result |", "|---|---|"]
    lines.extend(f"| `{spec.name}` | {spec.short_sample} |" for spec in METRIC_SPECS)
    return lines


def _property_names(cls: type) -> list[str]:
    """Return public property names declared on a class."""
    return sorted(
        name
        for name, value in inspect.getmembers(cls)
        if isinstance(value, property) and not name.startswith("_")
    )


def main() -> None:
    """Write docs/metrics.md."""
    lines = [
        "# Metrics",
        "",
        "Generated from `metriq.api.registry`; do not edit by hand.",
        "",
        "## Scalar metrics",
        "",
        *_scalar_table(),
        "",
        "## Benchmark metrics",
        "",
        "Available as top-level functions and through `prepared.compare(benchmark)`.",
        "",
        *[f"- `{name}`" for name in _property_names(fs.BenchmarkMetrics)],
        "",
        "## Rolling metrics",
        "",
        *[f"- `{name}`" for name in sorted(n for n in fs.__all__ if n.startswith("rolling_"))],
        "",
        "## Drawdown metrics",
        "",
        *[
            f"- `{name}`"
            for name in (
                "drawdown",
                "max_drawdown",
                "avg_drawdown",
                "avg_drawdown_days",
                "Drawdown",
                "DrawdownDuration",
                "DrawdownSummary",
                "Drawdown.duration",
                "Drawdown.avg_time_to_trough_days",
                "Drawdown.avg_recovery_days",
                "Drawdown.avg_underwater_days",
                "Drawdown.max_recovery_days",
                "Drawdown.longest_underwater_days",
            )
        ],
        "",
        "## Inference",
        "",
        "- `minimum_track_record_length`",
        "- `min_trl`",
        "- `MinimumTrackRecordLength`",
        "",
    ]
    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
