"""Canonical pure functions of the official API.

Every function accepts either a :class:`~metriq.api.prepared.Prepared`
instance or raw values plus dates.  The :class:`Prepared` methods are thin
wrappers around these functions, so the two entry points can never drift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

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
    return Metrics(data)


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


def excess_sharpe(
    data: object,
    benchmark: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
    benchmark_dates: object | None = None,
    benchmark_kind: str = "returns",
) -> float:
    """Return the per-period mean active return over its sample deviation."""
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
    return core_benchmark.excess_sharpe(values, bench)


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
    risk_free: float = 0.0,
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
        risk_free=risk_free,
        annualization=prepared.annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )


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
