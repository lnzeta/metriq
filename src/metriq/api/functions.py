"""Canonical pure functions of the official API.

Every function accepts either a :class:`~metriq.api.prepared.Prepared`
instance or raw values plus dates.  The :class:`Prepared` methods are thin
wrappers around these functions, so the two entry points can never drift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from metriq.api.drawdown import Drawdown
from metriq.core import benchmark as core_benchmark
from metriq.core import drawdown as core_drawdown
from metriq.core import inference as core_inference
from metriq.core import metrics as core_metrics
from metriq.core import periods as core_periods
from metriq.core import returns as core_returns
from metriq.core import risk as core_risk
from metriq.core import rolling as core_rolling

if TYPE_CHECKING:
    from metriq.api.namespace import Metrics
    from metriq.api.prepared import Prepared, RfValue
    from metriq.core.dates import Frequency
    from metriq.core.types import FloatArray

_DEFAULT_ANNUALIZATION = 252.0


def _scalar_rf(data: Prepared, rf: float | object | None) -> float:
    """Return a finite scalar risk-free rate for scalar-only core metrics."""
    value = data.rf if rf is None else rf
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 0:
        msg = "this metric requires a scalar risk-free rate"
        raise TypeError(msg)
    return float(array.item())


def _override_prepared(
    data: Prepared,
    dates: object | None,
    *,
    kind: str,
    annualization: float | None,
    rf: float | object | None,
    name: str | None,
) -> Prepared:
    """Validate explicit overrides for an already prepared series."""
    from metriq.api.prepared import Prepared  # noqa: PLC0415

    if dates is not None:
        msg = "dates must not be supplied together with a Prepared instance"
        raise TypeError(msg)
    if kind not in ("auto", data.kind):
        msg = f"kind {kind!r} conflicts with the prepared kind {data.kind!r}"
        raise ValueError(msg)
    if name is not None:
        msg = "name is fixed when the input is already prepared"
        raise TypeError(msg)
    if annualization is None and rf is None:
        return data
    risk_free = data.rf if rf is None else cast("RfValue", rf)
    return Prepared(
        values=data.values,
        dates=data.dates,
        kind=data.kind,
        annualization=data.annualization if annualization is None else annualization,
        rf=risk_free,
        name=data.name,
    )


def _resolve(
    data: object,
    dates: object | None,
    *,
    kind: str,
    annualization: float | None,
    rf: float | object | None,
    name: str | None,
) -> Prepared:
    """Normalize a ``Prepared`` or raw input into a prepared series."""
    from metriq.api.prepare import prepare  # noqa: PLC0415
    from metriq.api.prepared import Prepared  # noqa: PLC0415

    if isinstance(data, Prepared):
        return _override_prepared(
            data,
            dates,
            kind=kind,
            annualization=annualization,
            rf=rf,
            name=name,
        )
    return prepare(
        data,
        dates=dates,
        kind=kind,
        annualization=_DEFAULT_ANNUALIZATION if annualization is None else annualization,
        rf=0.0 if rf is None else rf,
        name=name,
    )


def metrics(data: Prepared) -> Metrics:
    """Return a lazy metric namespace for a prepared series."""
    from metriq.api.namespace import Metrics  # noqa: PLC0415
    from metriq.api.prepared import Prepared  # noqa: PLC0415

    if not isinstance(data, Prepared):
        msg = f"metrics() requires a Prepared instance, got {type(data).__name__}"
        raise TypeError(msg)
    return Metrics(data, values=data._metric_values())  # noqa: SLF001


def _resolve_benchmark(
    benchmark: object,
    benchmark_dates: object | None,
    *,
    benchmark_kind: str = "returns",
    fallback_dates: object | None = None,
) -> tuple[object, object]:
    """Normalize a benchmark into values and dates without importing pandas."""
    from metriq.api.prepare import prepare  # noqa: PLC0415
    from metriq.api.prepared import Prepared  # noqa: PLC0415

    if isinstance(benchmark, Prepared):
        return benchmark.values, benchmark.dates
    if benchmark_dates is None:
        try:
            prepared_benchmark = prepare(benchmark, kind=benchmark_kind)
        except ValueError as exc:
            if fallback_dates is None or "dates are required" not in str(exc):
                raise
            prepared_benchmark = prepare(
                benchmark,
                dates=fallback_dates,
                kind=benchmark_kind,
            )
        return prepared_benchmark.values, prepared_benchmark.dates
    prepared_benchmark = prepare(benchmark, dates=benchmark_dates, kind=benchmark_kind)
    return prepared_benchmark.values, prepared_benchmark.dates


def _aligned_benchmark(
    data: object,
    dates: object | None,
    benchmark: object,
    benchmark_dates: object | None,
    *,
    kind: str,
    annualization: float | None,
    name: str | None,
    benchmark_kind: str = "returns",
) -> tuple[FloatArray, FloatArray, Prepared]:
    """Prepare a strategy and align it with a benchmark on common dates."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    benchmark_values, benchmark_dates_array = _resolve_benchmark(
        benchmark,
        benchmark_dates,
        benchmark_kind=benchmark_kind,
        fallback_dates=prepared.dates,
    )
    aligned = core_periods.align_benchmark_returns(
        prepared.returns,
        prepared.dates,
        benchmark_values,
        benchmark_dates_array,
    )
    return aligned.values, cast("FloatArray", aligned.benchmark), prepared


def downside_risk(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    required_return: float = 0.0,
    annualize: bool = True,
) -> float:
    """Return the downside deviation below a required return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_benchmark.downside_risk(
        prepared.returns,
        required_return=required_return,
        annualization=prepared.annualization,
        annualize=annualize,
    )


def stability(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return the R-squared of cumulative log returns against time."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_benchmark.stability_of_timeseries(prepared.returns)


def capture(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the annualized capture ratio against a benchmark."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.capture(values, bench, annualization=prepared.annualization)


def up_capture(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the capture ratio in non-negative benchmark periods."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.up_capture(values, bench, annualization=prepared.annualization)


def down_capture(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the capture ratio in negative benchmark periods."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.down_capture(values, bench, annualization=prepared.annualization)


def up_down_capture(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the ratio of up-market to down-market capture."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.up_down_capture(
        values,
        bench,
        annualization=prepared.annualization,
    )


def batting_average(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> core_benchmark.BattingAverage:
    """Return overall, up-market, and down-market batting averages."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.batting_average(values, bench)


def information_ratio(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the per-period information ratio."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_metrics.information_ratio(values, bench)


def tracking_error(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    annualize: bool = True,
) -> float:
    """Return the tracking error of active returns."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.tracking_error(
        values,
        bench,
        annualization=prepared.annualization,
        annualize=annualize,
    )


def active_premium(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    basis: core_benchmark.ExcessBasis = "geometric",
) -> float:
    """Return the annualized active premium."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.active_premium(
        values,
        bench,
        annualization=prepared.annualization,
        basis=basis,
    )


def m_squared(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    excess: bool = False,
    basis: core_benchmark.ExcessBasis = "geometric",
    sortino: bool = False,
    return_basis: core_benchmark.MsquaredReturnBasis = "cagr",
) -> float:
    """Return the Modigliani-Modigliani M-squared measure."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.m_squared(
        values,
        bench,
        rf=_scalar_rf(prepared, rf),
        annualization=prepared.annualization,
        excess=excess,
        basis=basis,
        sortino=sortino,
        return_basis=return_basis,
    )


def annualized_information_ratio(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the annualized information ratio."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    ratio = core_metrics.information_ratio(values, bench)
    return ratio * float(np.sqrt(prepared.annualization))


def correlation(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the Pearson correlation with a benchmark."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_metrics.correlation(values, bench)


def r_squared(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the coefficient of determination against a benchmark."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_metrics.r_squared(values, bench)


def alpha_beta(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
    ddof: int = 0,
    alpha_basis: core_benchmark.AlphaBasis = "geometric",
) -> tuple[float, float]:
    """Return annualized alpha and beta against a benchmark."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.alpha_beta(
        values,
        bench,
        risk_free=_scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )


def alpha(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
    ddof: int = 0,
    alpha_basis: core_benchmark.AlphaBasis = "geometric",
) -> float:
    """Return annualized alpha against a benchmark."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    alpha_value, _ = core_benchmark.alpha_beta(
        values,
        bench,
        risk_free=_scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )
    return alpha_value


def beta(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
    ddof: int = 0,
    alpha_basis: core_benchmark.AlphaBasis = "geometric",
) -> float:
    """Return benchmark beta."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    _, beta_value = core_benchmark.alpha_beta(
        values,
        bench,
        risk_free=_scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )
    return beta_value


def treynor_ratio(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
) -> float:
    """Return the Treynor ratio against a benchmark."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_metrics.treynor_ratio(
        values,
        bench,
        _scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
    )


def up_alpha_beta(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
    ddof: int = 0,
    alpha_basis: core_benchmark.AlphaBasis = "geometric",
) -> tuple[float, float]:
    """Return alpha and beta in non-negative benchmark periods."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.up_alpha_beta(
        values,
        bench,
        risk_free=_scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )


def down_alpha_beta(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
    ddof: int = 0,
    alpha_basis: core_benchmark.AlphaBasis = "geometric",
) -> tuple[float, float]:
    """Return alpha and beta in negative benchmark periods."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.down_alpha_beta(
        values,
        bench,
        risk_free=_scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )


def beta_fragility_heuristic(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the beta-fragility heuristic."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_benchmark.beta_fragility_heuristic(values, bench)


def _risk_drawdowns(
    prepared: Prepared,
    *,
    baseline: core_drawdown.BaselinePolicy = "explicit",
) -> FloatArray:
    """Return the drawdown series used by drawdown risk measures."""
    return core_drawdown.drawdown_series(
        prepared.prices,
        baseline=baseline,
        from_returns=prepared.kind == "returns",
    )


def evar(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    beta: float = 0.95,
    sample_weight: object | None = None,
) -> float:
    """Return the entropic value at risk of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(core_risk.evar(prepared.returns, beta=beta, sample_weight=sample_weight))


def edar(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    beta: float = 0.95,
    sample_weight: object | None = None,
    drawdown_baseline: core_drawdown.BaselinePolicy = "explicit",
) -> float:
    """Return the entropic drawdown at risk."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    drawdowns = _risk_drawdowns(prepared, baseline=drawdown_baseline)
    return float(core_risk.edar(drawdowns, beta=beta, sample_weight=sample_weight))


def dar(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    beta: float = 0.95,
    sample_weight: object | None = None,
    drawdown_baseline: core_drawdown.BaselinePolicy = "explicit",
) -> float:
    """Return the drawdown at risk."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    drawdowns = _risk_drawdowns(prepared, baseline=drawdown_baseline)
    return float(core_risk.dar(drawdowns, beta=beta, sample_weight=sample_weight))


def cdar(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    beta: float = 0.95,
    sample_weight: object | None = None,
    drawdown_baseline: core_drawdown.BaselinePolicy = "explicit",
) -> float:
    """Return the conditional drawdown at risk."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    drawdowns = _risk_drawdowns(prepared, baseline=drawdown_baseline)
    return float(core_risk.cdar(drawdowns, beta=beta, sample_weight=sample_weight))


def gini(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return the Gini mean difference of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return float(core_risk.gini_mean_difference(prepared.returns))


def mad(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    sample_weight: object | None = None,
) -> float:
    """Return the mean absolute deviation of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(core_risk.mean_absolute_deviation(prepared.returns, sample_weight=sample_weight))


def entropic_risk(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    theta: float = 1.0,
    sample_weight: object | None = None,
) -> float:
    """Return the entropic risk measure of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(
        core_risk.entropic_risk_measure(
            prepared.returns,
            theta=theta,
            sample_weight=sample_weight,
        )
    )


def first_lower_partial_moment(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    threshold: float = 0.0,
    sample_weight: object | None = None,
) -> float:
    """Return the first lower partial moment below a threshold."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(
        core_risk.first_lower_partial_moment(
            prepared.returns,
            threshold=threshold,
            sample_weight=sample_weight,
        )
    )


def fourth_lower_partial_moment(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    threshold: float = 0.0,
    sample_weight: object | None = None,
) -> float:
    """Return the fourth lower partial moment below a threshold."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(
        core_risk.fourth_lower_partial_moment(
            prepared.returns,
            threshold=threshold,
            sample_weight=sample_weight,
        )
    )


def probabilistic_sharpe_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    risk_free_rate: float = 0.0,
) -> float:
    """Return the probabilistic Sharpe ratio against a zero benchmark."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_inference.probabilistic_sharpe_ratio(
        prepared.returns,
        risk_free_rate=risk_free_rate,
        annualization=prepared.annualization,
    )


def minimum_track_record_length(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
    risk_free_rate: float = 0.0,
    include_skewness: bool = True,
    include_kurtosis: bool = True,
) -> core_inference.MinimumTrackRecordLength:
    """Return the minimum track record length for a Sharpe ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_inference.minimum_track_record_length(
        prepared.returns,
        benchmark_sharpe=benchmark_sharpe,
        confidence=confidence,
        annualization=prepared.annualization,
        risk_free_rate=risk_free_rate,
        include_skewness=include_skewness,
        include_kurtosis=include_kurtosis,
    )


min_trl = minimum_track_record_length


def deflated_sharpe_ratio(
    data: object,
    trial_sharpe_ratios: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    risk_free_rate: float = 0.0,
) -> float:
    """Return the deflated Sharpe ratio after a selection search."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_inference.deflated_sharpe_ratio(
        prepared.returns,
        trial_sharpe_ratios,
        risk_free_rate=risk_free_rate,
        annualization=prepared.annualization,
    )


def expected_max_sharpe_ratio(
    n_trials: float,
    trial_sharpe_ratio_std: float,
    trial_sharpe_ratio_mean: float = 0.0,
) -> float:
    """Return the expected maximum Sharpe ratio across independent trials."""
    return core_inference.expected_max_sharpe_ratio(
        n_trials,
        trial_sharpe_ratio_std,
        trial_sharpe_ratio_mean,
    )


def sharpe_confidence_interval(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    method: str = "iid_normal",
    confidence: float = 0.95,
    n_lags: int | None = None,
    risk_free: float = 0.0,
    null_sharpe: float = 0.0,
) -> core_inference.SharpeConfidenceInterval:
    """Return a confidence interval for the annualized Sharpe ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_inference.sharpe_confidence_interval(
        prepared.returns,
        method=method,
        confidence=confidence,
        n_lags=n_lags,
        annualization=prepared.annualization,
        risk_free=risk_free,
        null_sharpe=null_sharpe,
    )


def sharpe_difference_test(
    data: object,
    other: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    other_dates: object | None = None,
    other_kind: str = "returns",
    n_lags: int = 3,
) -> core_inference.SharpeDifferenceTest:
    """Return the paired Sharpe-difference test for two aligned samples."""
    values, other_values, prepared = _aligned_benchmark(
        data,
        dates,
        other,
        other_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=other_kind,
    )
    return core_inference.sharpe_difference_test(
        values,
        other_values,
        n_lags=n_lags,
        annualization=prepared.annualization,
    )


def rolling_sharpe(
    data: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    rf: float = 0.0,
    annualize: bool = True,
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return a rolling Sharpe ratio with leading NaNs."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_rolling.rolling_sharpe(
        prepared.returns,
        window,
        rf=rf,
        annualization=prepared.annualization,
        annualize=annualize,
        ddof=ddof,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_sortino(
    data: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    required_return: float = 0.0,
    annualize: bool = True,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return a rolling Sortino ratio with leading NaNs."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_rolling.rolling_sortino(
        prepared.returns,
        window,
        required_return=required_return,
        annualization=prepared.annualization,
        annualize=annualize,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_volatility(
    data: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    annualize: bool = True,
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling volatility with leading NaNs."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_rolling.rolling_volatility(
        prepared.returns,
        window,
        annualization=prepared.annualization,
        annualize=annualize,
        ddof=ddof,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_beta(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling benchmark beta with leading NaNs."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_beta(
        values,
        bench,
        window,
        ddof=ddof,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_alpha(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float = 0.0,
    ddof: int = 1,
    alpha_basis: core_rolling.RollingAlphaBasis = "geometric",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling benchmark alpha with leading NaNs."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_alpha(
        values,
        bench,
        window,
        risk_free=risk_free,
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_capture(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling capture with leading NaNs."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_capture(
        values,
        bench,
        window,
        annualization=prepared.annualization,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_downside_risk(
    data: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    required_return: float = 0.0,
    annualize: bool = True,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling downside deviation with leading NaNs."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_rolling.rolling_downside_risk(
        prepared.returns,
        window,
        required_return=required_return,
        annualization=prepared.annualization,
        annualize=annualize,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_excess_sharpe(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    ddof: int = 1,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling excess Sharpe ratio with leading NaNs."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_excess_sharpe(
        values,
        bench,
        window,
        ddof=ddof,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_alpha_beta(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    risk_free: float | None = None,
    ddof: int = 1,
    alpha_basis: core_rolling.RollingAlphaBasis = "geometric",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return rolling alpha and beta with leading NaNs."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_alpha_beta(
        values,
        bench,
        window,
        risk_free=_scalar_rf(prepared, risk_free),
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_up_capture(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling up-market capture with leading NaNs."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_up_capture(
        values,
        bench,
        window,
        annualization=prepared.annualization,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_down_capture(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling down-market capture with leading NaNs."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_down_capture(
        values,
        bench,
        window,
        annualization=prepared.annualization,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_up_down_capture(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return the rolling up/down capture ratio with leading NaNs."""
    values, bench, prepared = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=annualization,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_up_down_capture(
        values,
        bench,
        window,
        annualization=prepared.annualization,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_max_drawdown(
    data: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling maximum drawdown with leading NaNs."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_rolling.rolling_max_drawdown(
        prepared.values,
        window,
        kind=prepared.kind,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_cagr(
    data: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling CAGR with leading NaNs."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_rolling.rolling_cagr(
        prepared.returns,
        window,
        annualization=prepared.annualization,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def rolling_correlation(
    data: object,
    benchmark: object,
    window: int,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling Pearson correlation with leading NaNs."""
    values, bench, _ = _aligned_benchmark(
        data,
        dates,
        benchmark,
        benchmark_dates,
        kind=kind,
        annualization=None,
        name=name,
        benchmark_kind=benchmark_kind,
    )
    return core_rolling.rolling_correlation(
        values,
        bench,
        window,
        nan_policy=nan_policy,
        min_periods=min_periods,
    )


def cagr(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    basis: core_metrics.CagrBasis = "calendar",
) -> float:
    """Return the compound annual growth rate."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.cagr(
        prepared.values,
        prepared.dates,
        kind=prepared.kind,
        basis=basis,
        annualization=prepared.annualization,
    )


def mean(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    annualize: bool = True,
) -> float:
    """Return the arithmetic mean return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.mean_return(
        prepared.returns,
        annualization=prepared.annualization,
        annualize=annualize,
    )


def volatility(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    annualize: bool = True,
) -> float:
    """Return the sample volatility of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.volatility(
        prepared.returns,
        annualization=prepared.annualization,
        annualize=annualize,
    )


def sharpe(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    annualize: bool = True,
    drop_first_excess: bool = False,
    zero_risk: core_metrics.ZeroRisk = "nan",
) -> float:
    """Return the Sharpe ratio of excess returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.sharpe(
        prepared.returns,
        prepared.rf,
        annualization=prepared.annualization,
        annualize=annualize,
        drop_first_excess=drop_first_excess,
        zero_risk=zero_risk,
    )


def sortino(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    annualize: bool = True,
    drop_first_excess: bool = False,
    zero_risk: core_metrics.ZeroRisk = "nan",
) -> float:
    """Return the Sortino ratio of excess returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.sortino(
        prepared.returns,
        prepared.rf,
        annualization=prepared.annualization,
        annualize=annualize,
        drop_first_excess=drop_first_excess,
        zero_risk=zero_risk,
    )


def calmar(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    cagr_basis: core_metrics.CagrBasis = "calendar",
    drawdown_baseline: core_drawdown.BaselinePolicy = "running_max",
) -> float:
    """Return the Calmar ratio (CAGR divided by absolute max drawdown)."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.calmar(
        prepared.values,
        prepared.dates,
        kind=prepared.kind,
        annualization=prepared.annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
    )


def _drawdown_episodes(
    prepared: Prepared,
    *,
    baseline: core_drawdown.BaselinePolicy,
    episode_policy: core_drawdown.EpisodePolicy,
) -> core_drawdown.DrawdownEpisodes:
    """Return episodes for an aggregate drawdown statistic."""
    result = core_drawdown.drawdown_result(
        prepared.prices,
        prepared.dates,
        baseline=baseline,
        episode_policy=episode_policy,
        from_returns=prepared.kind == "returns",
    )
    return result.episodes


def avg_drawdown(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    baseline: core_drawdown.BaselinePolicy = "running_max",
    episode_policy: core_drawdown.EpisodePolicy = "recovery",
) -> float:
    """Return the mean drawdown episode depth."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    episodes = _drawdown_episodes(
        prepared,
        baseline=baseline,
        episode_policy=episode_policy,
    )
    return core_drawdown.avg_drawdown(episodes)


def avg_drawdown_days(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    baseline: core_drawdown.BaselinePolicy = "running_max",
    episode_policy: core_drawdown.EpisodePolicy = "recovery",
) -> float:
    """Return the mean drawdown episode length in calendar days."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    episodes = _drawdown_episodes(
        prepared,
        baseline=baseline,
        episode_policy=episode_policy,
    )
    return core_drawdown.avg_drawdown_days(episodes)


def max_drawdown(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    baseline: core_drawdown.BaselinePolicy = "running_max",
) -> float:
    """Return the maximum drawdown as a negative fraction."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_drawdown.max_drawdown(
        prepared.prices,
        baseline=baseline,
        from_returns=prepared.kind == "returns",
    )


def total_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    compounded: bool = True,
) -> float:
    """Return the total return over the observed sample."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.total_return(prepared.values, kind=prepared.kind, compounded=compounded)


def skew(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return the unbiased Fisher skewness of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.skew(prepared.returns)


def kurtosis(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return the unbiased Fisher excess kurtosis of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.kurtosis(prepared.returns)


def best(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the best return, optionally within calendar periods."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.best(prepared.returns, prepared.dates, freq=freq, compounded=compounded)


def worst(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the worst return, optionally within calendar periods."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.worst(prepared.returns, prepared.dates, freq=freq, compounded=compounded)


def win_rate(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the share of positive non-zero returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.win_rate(prepared.returns, prepared.dates, freq=freq, compounded=compounded)


def profit_factor(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return gross wins divided by gross losses."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.profit_factor(prepared.returns)


def var(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    sigma: float = 1.0,
    confidence: float = 0.95,
) -> float:
    """Return parametric normal Value at Risk."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.value_at_risk(prepared.returns, sigma=sigma, confidence=confidence)


def cvar(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    sigma: float = 1.0,
    confidence: float = 0.95,
    method: core_metrics.CvarMethod = "normal",
) -> float:
    """Return Conditional Value at Risk (expected shortfall)."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.conditional_value_at_risk(
        prepared.returns,
        sigma=sigma,
        confidence=confidence,
        method=method,
    )


def adjusted_sortino(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    annualize: bool = True,
    smart: bool = False,
    smart_penalty: float | None = None,
) -> float:
    """Return the adjusted Sortino ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.adjusted_sortino(
        prepared.returns,
        prepared.rf,
        annualization=prepared.annualization,
        annualize=annualize,
        smart=smart,
        smart_penalty=smart_penalty,
    )


def omega(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    required_return: float = 0.0,
) -> float:
    """Return the Omega ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.omega(
        prepared.returns,
        prepared.rf,
        required_return=required_return,
        annualization=prepared.annualization,
    )


def gain_to_pain_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    freq: Frequency | None = None,
) -> float:
    """Return Schwager's gain-to-pain ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.gain_to_pain_ratio(prepared.returns, prepared.dates, freq=freq)


def avg_up_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the mean positive return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.avg_up_return(prepared.returns)


def avg_down_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the mean non-positive return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.avg_down_return(prepared.returns)


def positive_share(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    exclude_first: bool = False,
) -> float:
    """Return the share of positive observations."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.positive_share(prepared.returns, exclude_first=exclude_first)


def win_year_rate(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    exclude_first: bool = False,
    denominator: core_metrics.WinRateDenominator = "observed",
    compounded: bool = True,
) -> float:
    """Return the share of positive calendar-year returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    yearly = core_periods.yearly_returns(
        prepared.returns,
        prepared.dates,
        compounded=compounded,
    ).values
    return core_metrics.win_year_rate(
        yearly,
        exclude_first=exclude_first,
        denominator=denominator,
    )


def twelve_month_win_rate(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    resampled: bool = False,
) -> float:
    """Return the share of positive rolling twelve-month returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.twelve_month_win_rate(
        prepared.prices,
        prepared.dates,
        resampled=resampled,
    )


def autocorr_penalty(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the autocorrelation penalty factor."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.autocorr_penalty(prepared.returns)


def exposure(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the share of periods with a non-zero return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.exposure(prepared.returns)


def avg_win_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the mean strictly positive return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.avg_win_return(
        prepared.returns,
        prepared.dates,
        freq=freq,
        compounded=compounded,
    )


def avg_loss_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the mean strictly negative return."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.avg_loss_return(
        prepared.returns,
        prepared.dates,
        freq=freq,
        compounded=compounded,
    )


def payoff_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the average win over the absolute average loss."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.payoff_ratio(prepared.returns)


def win_loss_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the win-loss ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.win_loss_ratio(prepared.returns)


def tail_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    cutoff: float = 0.95,
) -> float:
    """Return the upper-tail to lower-tail ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.tail_ratio(prepared.returns, cutoff=cutoff)


def outlier_win_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    quantile: float = 0.99,
) -> float:
    """Return the upper-outlier ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.outlier_win_ratio(prepared.returns, quantile=quantile)


def outlier_loss_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    quantile: float = 0.01,
) -> float:
    """Return the lower-outlier ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.outlier_loss_ratio(prepared.returns, quantile=quantile)


def common_sense_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    zero_loss: core_metrics.ZeroLoss = "inf",
) -> float:
    """Return the common-sense ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.common_sense_ratio(prepared.returns, zero_loss=zero_loss)


def cpc_index(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    zero_loss: core_metrics.ZeroLoss = "inf",
) -> float:
    """Return the CPC index."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.cpc_index(prepared.returns, zero_loss=zero_loss)


def recovery_factor(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
) -> float:
    """Return the recovery factor."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.recovery_factor(prepared.returns, _scalar_rf(prepared, rf))


def ulcer_index(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the Ulcer Index."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.ulcer_index(prepared.returns)


def serenity_index(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
) -> float:
    """Return the Serenity Index."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.serenity_index(prepared.returns, _scalar_rf(prepared, rf))


def window_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    months: int | None = None,
    since: Literal["month", "year"] | None = None,
    compounded: bool = True,
) -> float:
    """Return the compounded return over a trailing calendar window."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    if months is None and since is None:
        months = 1
    return core_metrics.window_return(
        prepared.returns,
        prepared.dates,
        months=months,
        since=since,
        compounded=compounded,
    )


def window_cagr(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    months: int | None = None,
    compounded: bool = True,
) -> float:
    """Return the CAGR over a trailing calendar-month window."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    if months is None:
        months = 1
    return core_metrics.window_cagr(
        prepared.returns,
        prepared.dates,
        months=months,
        compounded=compounded,
        annualization=prepared.annualization,
    )


def anchored_cagr(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    years: int = 1,
) -> float:
    """Return a CAGR from a calendar anchor to the last price."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.anchored_cagr(
        prepared.prices,
        prepared.dates,
        years,
        annualization=prepared.annualization,
    )


def expected_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    freq: Frequency | None = None,
    compounded: bool = True,
) -> float:
    """Return the geometric mean return per period."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.expected_return(
        prepared.returns,
        prepared.dates,
        freq=freq,
        compounded=compounded,
    )


def avg_nonzero_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the mean return excluding exact zeros."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.avg_nonzero_return(prepared.returns)


def profit_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the profit ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.profit_ratio(prepared.returns)


def risk_return_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the mean return over sample volatility."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.risk_return_ratio(prepared.returns)


def ulcer_performance_index(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
) -> float:
    """Return the Ulcer Performance Index."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.ulcer_performance_index(prepared.returns, _scalar_rf(prepared, rf))


def risk_adjusted_return(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    cagr_periods: float | None = None,
    compounded: bool = True,
) -> float:
    """Return the CAGR of excess returns divided by exposure."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.risk_adjusted_return(
        prepared.returns,
        prepared.rf,
        annualization=prepared.annualization,
        cagr_periods=prepared.annualization if cagr_periods is None else cagr_periods,
        compounded=compounded,
    )


def kelly_criterion(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the fixed-odds Kelly fraction."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.kelly_criterion(prepared.returns)


def risk_of_ruin(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the gambler's-ruin probability."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.risk_of_ruin(prepared.returns)


def consecutive_wins(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the longest run of strictly positive returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(core_metrics.consecutive_wins(prepared.returns))


def consecutive_losses(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the longest run of strictly negative returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return float(core_metrics.consecutive_losses(prepared.returns))


def to_returns(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> FloatArray:
    """Return the prepared simple returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return prepared.returns


def to_prices(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> FloatArray:
    """Return the prepared price levels."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return prepared.prices


def to_excess_returns(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    drop_first: bool = False,
) -> FloatArray:
    """Return prepared returns minus the risk-free rate."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_returns.excess_returns(
        prepared.returns,
        prepared.rf,
        annualization=prepared.annualization,
        drop_first=drop_first,
    )


def drawdown(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    baseline: core_drawdown.BaselinePolicy = "running_max",
    episode_policy: core_drawdown.EpisodePolicy = "recovery",
    include_clean_depth: bool = False,
) -> Drawdown:
    """Return the drawdown series, episodes, and maximum drawdown."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    result = core_drawdown.drawdown_result(
        prepared.prices,
        prepared.dates,
        baseline=baseline,
        episode_policy=episode_policy,
        include_clean_depth=include_clean_depth,
        from_returns=prepared.kind == "returns",
    )
    observed = result.series[~np.isnan(result.series)]
    maximum = float(observed.min()) if observed.size else float("nan")
    return Drawdown(
        series=result.series,
        dates=result.dates,
        episodes=result.episodes,
        max_drawdown=maximum,
    )
