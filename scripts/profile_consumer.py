"""Profile metriq's consumer-facing API under cProfile.

Exercises the public API the way a library consumer would (prepare, metrics,
drawdown, comparison, minimum track record length, rolling metrics, batch) on
deterministic data, then writes machine-readable artifacts:

- ``profile.json``: per-scenario wall-clock medians plus, for each profile,
  top frames by cumulative and total time, caller -> callee edges among them,
  and the aggregate collapsed external bucket.
- ``cold.prof``: first profiled call of every scenario, so lazy imports and
  numba JIT startup are included.
- ``steady.prof``: the same loop after warmup, so only steady-state cost
  remains.

Outputs default to ``tmp/profile/``, which is gitignored.  With
``--no-cprofile`` the workloads run without any profiler, for external
samplers such as pyinstrument or py-spy.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import metriq as mq

if TYPE_CHECKING:
    from collections.abc import Callable

_ROOT = Path(__file__).resolve().parents[1]
_DRIVER = Path(__file__).resolve()
_METRIQ_ROOT = Path(mq.__file__).resolve().parent
_EXTERNAL = "external"
_SCHEMA = "metriq-profile/1"


@dataclass(frozen=True, slots=True)
class Scenario:
    """One consumer-facing operation exercised by the profiler."""

    name: str
    run: Callable[[Workload], object]


@dataclass(frozen=True, slots=True)
class Workload:
    """Deterministic inputs shared by every scenario."""

    returns: np.ndarray
    benchmark: np.ndarray
    dates: np.ndarray
    panel: np.ndarray
    prepared: mq.Metrics
    other: mq.Metrics
    drawdown: mq.Drawdown
    comparison: mq.BenchmarkMetrics

    def scenarios(self) -> list[Scenario]:
        """Return the scenario list in a stable order."""
        return [
            Scenario("prepare", _scenario_prepare),
            Scenario("metrics_all", _scenario_metrics_all),
            Scenario("metrics_selected", _scenario_metrics_selected),
            Scenario("metrics_namespace", _scenario_metrics_namespace),
            Scenario("drawdown", _scenario_drawdown),
            Scenario("drawdown_details", _scenario_drawdown_details),
            Scenario("drawdown_aggregates", _scenario_drawdown_aggregates),
            Scenario("compare", _scenario_compare),
            Scenario("m_squared", _scenario_m_squared),
            Scenario("minimum_track_record_length", _scenario_minimum_track_record_length),
            Scenario("rolling_sharpe", _scenario_rolling_sharpe),
            Scenario("batch", _scenario_batch),
        ]


def _scenario_prepare(workload: Workload) -> object:
    """Prepare a validated series from raw returns."""
    return mq.metrics(workload.returns, dates=workload.dates, kind="returns")


def _scenario_metrics_all(workload: Workload) -> object:
    """Compute every scalar metric."""
    return workload.prepared.compute(eager=True)


def _scenario_metrics_selected(workload: Workload) -> object:
    """Compute a hand-picked metric subset."""
    return {
        name: getattr(workload.prepared, name)()
        for name in ("cagr", "volatility", "sharpe", "sortino")
    }


def _scenario_metrics_namespace(workload: Workload) -> object:
    """Read one metric through the lazy metrics namespace."""
    return workload.prepared.compute().sharpe


def _scenario_drawdown(workload: Workload) -> object:
    """Build the drawdown series object."""
    return workload.prepared.drawdown()


def _scenario_drawdown_details(workload: Workload) -> object:
    """Read per-episode drawdown records."""
    return workload.drawdown.details()


def _scenario_drawdown_aggregates(workload: Workload) -> object:
    """Read aggregate drawdown statistics."""
    drawdown = workload.drawdown
    return (
        drawdown.avg_drawdown(),
        drawdown.avg_length_days(),
        drawdown.longest_length_days(),
    )


def _scenario_compare(workload: Workload) -> object:
    """Build the benchmark-relative metric namespace."""
    return workload.prepared.compare(workload.other)


def _scenario_m_squared(workload: Workload) -> object:
    """Read M-squared from an existing comparison."""
    return workload.comparison.m_squared()


def _scenario_minimum_track_record_length(workload: Workload) -> object:
    """Compute the minimum track record length."""
    return workload.prepared.minimum_track_record_length()


def _scenario_rolling_sharpe(workload: Workload) -> object:
    """Compute a 63-period rolling Sharpe ratio."""
    return workload.prepared.rolling_sharpe(63)


def _scenario_batch(workload: Workload) -> object:
    """Compute metrics for a 200-row return panel."""
    return mq.batch(workload.panel, workload.dates, kind="returns")


def _build_workload(n_obs: int, n_series: int, seed: int) -> Workload:
    """Return deterministic arrays and the objects each scenario reuses."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0004, 0.009, n_obs)
    benchmark = rng.normal(0.0002, 0.008, n_obs)
    dates = np.arange(n_obs).astype("datetime64[D]").astype("datetime64[ns]")
    panel = rng.normal(0.0004, 0.009, (n_series, n_obs))
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    other = mq.metrics(benchmark, dates=dates, kind="returns")
    return Workload(
        returns=returns,
        benchmark=benchmark,
        dates=dates,
        panel=panel,
        prepared=prepared,
        other=other,
        drawdown=prepared.drawdown(),
        comparison=prepared.compare(other),
    )


def _run(workload: Workload, scenarios: list[Scenario], loops: int) -> None:
    """Execute every scenario ``loops`` times."""
    for _ in range(loops):
        for scenario in scenarios:
            scenario.run(workload)


def _profile(workload: Workload, scenarios: list[Scenario], loops: int) -> cProfile.Profile:
    """Return a cProfile recording of ``loops`` scenario loops."""
    profile = cProfile.Profile()
    profile.enable()
    try:
        _run(workload, scenarios, loops)
    finally:
        profile.disable()
    return profile


def _time_scenarios(
    workload: Workload, scenarios: list[Scenario], repeats: int
) -> dict[str, dict[str, float]]:
    """Return median, min, and max wall-clock milliseconds per scenario."""
    timings: dict[str, dict[str, float]] = {}
    for scenario in scenarios:
        scenario.run(workload)
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            scenario.run(workload)
            samples.append(time.perf_counter() - start)
        timings[scenario.name] = {
            "runs": repeats,
            "median_ms": _ms(statistics.median(samples)),
            "min_ms": _ms(min(samples)),
            "max_ms": _ms(max(samples)),
        }
    return timings


def _ms(seconds: float) -> float:
    """Return seconds as milliseconds rounded to three decimals."""
    return round(seconds * 1000.0, 3)


def _pct(value: float, total: float) -> float:
    """Return ``value`` as a percentage of ``total``, or zero when empty."""
    return round(100.0 * value / total, 2) if total > 0.0 else 0.0


def _display(path: Path) -> str:
    """Return a repo-relative POSIX path when possible."""
    try:
        return path.relative_to(_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _frame_identity(filename: str) -> tuple[str, str]:
    """Return ``(module, display)`` for one cProfile frame."""
    if filename == "~" or filename.startswith("<"):
        return "external", filename
    resolved = Path(filename).resolve()
    if resolved == _DRIVER:
        return "driver", _display(_DRIVER)
    if resolved.is_relative_to(_METRIQ_ROOT):
        return "metriq", _display(resolved)
    return "external", resolved.as_posix()


def _keeps(module: str, mode: str) -> bool:
    """Return whether a frame module survives the requested frame filter."""
    if mode == "all":
        return True
    if mode == "mq":
        return module == "metriq"
    return module in {"metriq", "driver"}


def _summarize(path: Path, *, mode: str, top: int) -> dict[str, object]:
    """Return a machine-readable summary of the profile at ``path``."""
    stats = pstats.Stats(str(path))
    total_tt = stats.total_tt
    records: dict[str, dict[str, object]] = {}
    key_ids: dict[tuple[str, int, str], str] = {}
    external = {"frames": 0, "calls": 0, "primitive_calls": 0, "tottime_s": 0.0, "cumtime_s": 0.0}
    for key, counts in stats.stats.items():
        filename, lineno, function = key
        primitive_calls, calls, tottime, cumtime, _callers = counts
        module, display = _frame_identity(filename)
        if not _keeps(module, mode):
            key_ids[key] = _EXTERNAL
            external["frames"] += 1
            external["calls"] += calls
            external["primitive_calls"] += primitive_calls
            external["tottime_s"] += tottime
            external["cumtime_s"] += cumtime
            continue
        record_id = f"{display}:{lineno}:{function}"
        key_ids[key] = record_id
        records[record_id] = {
            "id": record_id,
            "module": module,
            "function": function,
            "file": display,
            "line": lineno,
            "calls": calls,
            "primitive_calls": primitive_calls,
            "tottime_ms": _ms(tottime),
            "cumtime_ms": _ms(cumtime),
            "tottime_pct": _pct(tottime, total_tt),
            "cumtime_pct": _pct(cumtime, total_tt),
        }

    ordered = list(records.values())
    by_cumtime = sorted(ordered, key=lambda record: record["cumtime_ms"], reverse=True)[:top]
    by_tottime = sorted(ordered, key=lambda record: record["tottime_ms"], reverse=True)[:top]
    selected = {record["id"] for record in (*by_cumtime, *by_tottime)}

    edges: dict[tuple[str, str], dict[str, object]] = {}
    for key, counts in stats.stats.items():
        callee_id = key_ids[key]
        if callee_id not in selected and callee_id != _EXTERNAL:
            continue
        for caller_key, (_cc, calls, _tt, cumtime) in counts[4].items():
            caller_id = key_ids.get(caller_key, _EXTERNAL)
            if caller_id == callee_id == _EXTERNAL:
                continue
            if caller_id not in selected and caller_id != _EXTERNAL:
                continue
            edge = edges.setdefault(
                (caller_id, callee_id),
                {"caller": caller_id, "callee": callee_id, "calls": 0, "cumtime_ms": 0.0},
            )
            edge["calls"] += calls
            edge["cumtime_ms"] = round(edge["cumtime_ms"] + _ms(cumtime), 3)

    summary: dict[str, object] = {
        "total_tt_ms": _ms(total_tt),
        "total_calls": stats.total_calls,
        "top_by_cumtime": by_cumtime,
        "top_by_tottime": by_tottime,
        "edges": sorted(edges.values(), key=lambda edge: edge["cumtime_ms"], reverse=True),
    }
    if external["frames"]:
        summary["external"] = {
            "frames": external["frames"],
            "calls": external["calls"],
            "primitive_calls": external["primitive_calls"],
            "tottime_ms": _ms(external["tottime_s"]),
            "cumtime_ms": _ms(external["cumtime_s"]),
            "note": "aggregated frames; times overlap because call trees are summed",
        }
    return summary


def _profile_block(
    profile: cProfile.Profile,
    path: Path,
    *,
    mode: str,
    top: int,
    note: str,
) -> dict[str, object]:
    """Write ``profile`` to ``path`` and return its JSON block."""
    profile.dump_stats(str(path))
    return {"prof": _display(path), "note": note, **_summarize(path, mode=mode, top=top)}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Return parsed command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-obs", type=int, default=5 * 252, help="observations per series")
    parser.add_argument("--n-series", type=int, default=200, help="rows in the batch panel")
    parser.add_argument("--repeats", type=int, default=5, help="profiled steady-state loops")
    parser.add_argument("--warmup", type=int, default=2, help="unprofiled warmup loops")
    parser.add_argument("--timing-repeats", type=int, default=5, help="runs per scenario")
    parser.add_argument("--top", type=int, default=25, help="frames kept per ranking")
    parser.add_argument(
        "--frames",
        choices=("all", "lib", "mq"),
        default="lib",
        help="frame filter: metriq plus driver, metriq-only, or every frame",
    )
    parser.add_argument("--out-dir", default="tmp/profile", help="artifact directory")
    parser.add_argument("--seed", type=int, default=20241204, help="synthetic data seed")
    parser.add_argument(
        "--no-cprofile",
        action="store_true",
        help="run the workloads only, for external samplers",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the workloads and write the profile artifacts."""
    args = _parse_args(argv)
    workload = _build_workload(args.n_obs, args.n_series, args.seed)
    scenarios = workload.scenarios()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.no_cprofile:
        _run(workload, scenarios, args.warmup + args.repeats)
        return

    profiles = {
        "cold": _profile_block(
            _profile(workload, scenarios, 1),
            out_dir / "cold.prof",
            mode=args.frames,
            top=args.top,
            note="first profiled call of every scenario; lazily imported code and JIT included",
        )
    }
    _run(workload, scenarios, args.warmup)
    timings = _time_scenarios(workload, scenarios, args.timing_repeats)
    profiles["steady"] = _profile_block(
        _profile(workload, scenarios, args.repeats),
        out_dir / "steady.prof",
        mode=args.frames,
        top=args.top,
        note=f"{args.repeats} loops after {args.warmup} warmup loops",
    )

    document = {
        "schema": _SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "metriq": version("metriq"),
            "platform": platform.platform(),
        },
        "workload": {
            "n_obs": args.n_obs,
            "n_series": args.n_series,
            "seed": args.seed,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "timing_repeats": args.timing_repeats,
            "frame_filter": args.frames,
            "top": args.top,
            "scenarios": [scenario.name for scenario in scenarios],
        },
        "timings_ms": timings,
        "profiles": profiles,
    }
    (out_dir / "profile.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
