"""Canonical pure functions of the official API.

Every function accepts a :class:`~metriq.api.metrics.Metrics` instance.
Supplied ``dates``/``kind`` must match the instance; ``annualization``,
``rf``, and ``name`` override the instance values when supplied.  The
:class:`Metrics` methods are thin wrappers around these functions, so the
two entry points can never drift.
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
from metriq.core.types import (
    as_datetime64_ns,
    as_float64_1d,
    as_kind,
    as_scalar_float,
)

if TYPE_CHECKING:
    from metriq.api.metrics import Metrics
    from metriq.core.dates import Frequency
    from metriq.core.periods import LookbackMode, NanPolicy
    from metriq.core.types import FloatArray

_DEFAULT_ANNUALIZATION = 252.0


def _scalar_rf(data: Metrics, rf: float | object | None) -> float:
    """Return a finite scalar risk-free rate for scalar-only core metrics."""
    value = data.rf if rf is None else rf
    try:
        return as_scalar_float(value, name="rf")
    except TypeError as exc:
        msg = "this metric requires a scalar risk-free rate"
        raise TypeError(msg) from exc


def _aggregate_rf(data: Metrics, rf: float | object | None) -> float:
    """Return the scalar risk-free aggregate for total-return-based metrics.

    These metrics subtract ``rf`` from a summed/compounded total.  A scalar
    rate passes through; a per-period series aggregates to its sum (NaN
    when any rate is missing), so array-``rf`` series compute a value
    instead of failing the whole ``compute()`` sweep.
    """
    value = data.rf if rf is None else rf
    if np.asarray(value).ndim == 0:
        return _scalar_rf(data, rf)
    rates = as_float64_1d(value, name="rf", allow_all_nan=True)
    if rates.size != data.n_obs:
        msg = f"rf length {rates.size} does not match values length {data.n_obs}"
        raise ValueError(msg)
    return float(np.sum(rates))


def _inference_pair(prepared: Metrics, rf: float | object | None) -> tuple[FloatArray, float]:
    """Return (returns, scalar rf) for core inference functions.

    A scalar rate passes through with the gross returns.  A per-period
    series is applied here via excess returns and the core receives a
    zero rate, which is the same excess computation the core would do.
    """
    value = prepared.rf if rf is None else rf
    if np.asarray(value).ndim == 0:
        return prepared.returns(), _scalar_rf(prepared, rf)
    return prepared.excess_returns(value), 0.0


def _per_period_rf(data: Metrics, rf: float | object | None) -> float:
    """Return the deannualized scalar risk-free rate for core regressions.

    The scalar ``rf`` (the prepared series' annualized rate, or an explicit
    annualized override) is deannualized, matching ``excess_returns``.
    """
    scalar = _scalar_rf(data, rf)
    rates = core_returns.deannualize_rates(np.array([scalar]), data.annualization)
    return float(rates[0])


def _resolve(
    data: object,
    dates: object | None,
    *,
    kind: str,
    annualization: float | None,
    rf: float | object | None,
    name: str | None,
) -> Metrics:
    """Validate overrides against a ``Metrics`` instance and apply them.

    ``dates`` and ``kind`` must match the instance when supplied;
    ``annualization``, ``rf``, and ``name`` override the instance values
    (rebuilding it) when supplied and different.
    """
    from metriq.api.metrics import Metrics  # noqa: PLC0415

    if not isinstance(data, Metrics):
        msg = f"expected a Metrics instance, got {type(data).__name__}"
        raise TypeError(msg)
    if dates is not None:
        tz = getattr(dates, "tz", None)
        if tz is not None:
            msg = f"dates must be timezone-naive, got {tz}"
            raise ValueError(msg)
        normalized = as_datetime64_ns(dates, n_obs=data.n_obs)
        if not np.array_equal(normalized, data.dates):
            msg = "dates do not match the Metrics instance dates"
            raise ValueError(msg)
    if kind != "auto":
        resolved_kind = as_kind(kind)
        if resolved_kind != data.kind:
            msg = f"kind {resolved_kind!r} does not match the Metrics instance kind {data.kind!r}"
            raise ValueError(msg)
    annualization_value = (
        data.annualization
        if annualization is None
        else as_scalar_float(annualization, name="annualization")
    )
    name_value = data.name if name is None else name
    if rf is None and annualization_value == data.annualization and name_value == data.name:
        return data
    return Metrics._create(  # noqa: SLF001
        data.values,
        data.dates,
        data.kind,
        annualization=annualization_value,
        rf=data.rf if rf is None else rf,
        name=name_value,
    )


def _resolve_benchmark(
    benchmark: object,
    benchmark_dates: object | None,
    *,
    benchmark_kind: str = "returns",
    fallback_dates: object | None = None,
) -> tuple[object, object]:
    """Normalize a benchmark into values and dates."""
    from metriq.api.metrics import Metrics  # noqa: PLC0415
    from metriq.api.metrics import metrics as build_metrics  # noqa: PLC0415

    if isinstance(benchmark, Metrics):
        return benchmark.returns(), benchmark.dates
    if benchmark_dates is None:
        try:
            prepared_benchmark = build_metrics(benchmark, kind=benchmark_kind)
        except ValueError as exc:
            if fallback_dates is None or "dates are required" not in str(exc):
                raise
            prepared_benchmark = build_metrics(
                benchmark,
                dates=fallback_dates,
                kind=benchmark_kind,
            )
        return prepared_benchmark.returns(), prepared_benchmark.dates
    prepared_benchmark = build_metrics(benchmark, dates=benchmark_dates, kind=benchmark_kind)
    return prepared_benchmark.returns(), prepared_benchmark.dates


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
) -> tuple[FloatArray, FloatArray, Metrics]:
    """Prepare a strategy and align it with a benchmark on common dates."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    benchmark_values, benchmark_dates_array = _resolve_benchmark(
        benchmark,
        benchmark_dates,
        benchmark_kind=benchmark_kind,
        fallback_dates=prepared.dates,
    )
    aligned = core_periods.align_benchmark_returns(
        prepared.returns(),
        prepared.dates,
        benchmark_values,
        benchmark_dates_array,
        from_returns=True,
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
        prepared.returns(),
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
    return core_benchmark.stability_of_timeseries(prepared.returns())


def _risk_drawdowns(
    prepared: Metrics,
    *,
    baseline: core_drawdown.BaselinePolicy = "explicit",
) -> FloatArray:
    """Return the drawdown series used by drawdown risk measures."""
    return core_drawdown.drawdown_series(
        prepared.prices(),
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
    return float(core_risk.evar(prepared.returns(), beta=beta, sample_weight=sample_weight))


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
    return float(core_risk.gini_mean_difference(prepared.returns()))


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
    return float(core_risk.mean_absolute_deviation(prepared.returns(), sample_weight=sample_weight))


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
            prepared.returns(),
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
            prepared.returns(),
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
            prepared.returns(),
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
    risk_free_rate: float | None = None,
) -> float:
    """Return the probabilistic Sharpe ratio against a zero benchmark."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    returns, scalar_rf = _inference_pair(prepared, risk_free_rate)
    return core_inference.probabilistic_sharpe_ratio(
        returns,
        risk_free_rate=scalar_rf,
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
    risk_free_rate: float | None = None,
    include_skewness: bool = True,
    include_kurtosis: bool = True,
) -> core_inference.MinimumTrackRecordLength:
    """Return the minimum track record length for a Sharpe ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    returns, scalar_rf = _inference_pair(prepared, risk_free_rate)
    return core_inference.minimum_track_record_length(
        returns,
        benchmark_sharpe=benchmark_sharpe,
        confidence=confidence,
        annualization=prepared.annualization,
        risk_free_rate=scalar_rf,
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
    risk_free_rate: float | None = None,
) -> float:
    """Return the deflated Sharpe ratio after a selection search."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    returns, scalar_rf = _inference_pair(prepared, risk_free_rate)
    return core_inference.deflated_sharpe_ratio(
        returns,
        trial_sharpe_ratios,
        risk_free_rate=scalar_rf,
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
    risk_free: float | None = None,
    null_sharpe: float = 0.0,
) -> core_inference.SharpeConfidenceInterval:
    """Return a confidence interval for the annualized Sharpe ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    returns, scalar_rf = _inference_pair(prepared, risk_free)
    return core_inference.sharpe_confidence_interval(
        returns,
        method=method,
        confidence=confidence,
        n_lags=n_lags,
        annualization=prepared.annualization,
        risk_free=scalar_rf,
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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.returns(),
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
    risk_free: float | None = None,
    ddof: int = 1,
    alpha_basis: core_rolling.RollingAlphaBasis = "geometric",
    nan_policy: str = "propagate",
    min_periods: int | None = None,
) -> FloatArray:
    """Return rolling benchmark alpha with leading NaNs.

    ``risk_free`` is an annualized scalar rate, deannualized before the
    regression; ``None`` uses the prepared series' ``rf``.
    """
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
        risk_free=_per_period_rf(prepared, risk_free),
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
        prepared.returns(),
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
    """Return rolling alpha and beta with leading NaNs.

    ``risk_free`` is an annualized scalar rate, deannualized before the
    regression; ``None`` uses the prepared series' ``rf``.
    """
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
        risk_free=_per_period_rf(prepared, risk_free),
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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.prices(),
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
    return core_metrics.skew(prepared.returns())


def kurtosis(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return the unbiased Fisher excess kurtosis of returns."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.kurtosis(prepared.returns())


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
    return core_metrics.best(prepared.returns(), prepared.dates, freq=freq, compounded=compounded)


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
    return core_metrics.worst(prepared.returns(), prepared.dates, freq=freq, compounded=compounded)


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
    return core_metrics.win_rate(
        prepared.returns(), prepared.dates, freq=freq, compounded=compounded
    )


def profit_factor(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    name: str | None = None,
) -> float:
    """Return gross wins divided by gross losses."""
    prepared = _resolve(data, dates, kind=kind, annualization=None, rf=None, name=name)
    return core_metrics.profit_factor(prepared.returns())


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
    return core_metrics.value_at_risk(prepared.returns(), sigma=sigma, confidence=confidence)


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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.returns(),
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
    return core_metrics.gain_to_pain_ratio(prepared.returns(), prepared.dates, freq=freq)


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
    return core_metrics.avg_up_return(prepared.returns())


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
    return core_metrics.avg_down_return(prepared.returns())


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
    return core_metrics.positive_share(prepared.returns(), exclude_first=exclude_first)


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
        prepared.returns(),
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
        prepared.prices(),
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
    return core_metrics.autocorr_penalty(prepared.returns())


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
    return core_metrics.exposure(prepared.returns())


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
        prepared.returns(),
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
        prepared.returns(),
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
    return core_metrics.payoff_ratio(prepared.returns())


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
    return core_metrics.win_loss_ratio(prepared.returns())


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
    return core_metrics.tail_ratio(prepared.returns(), cutoff=cutoff)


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
    return core_metrics.outlier_win_ratio(prepared.returns(), quantile=quantile)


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
    return core_metrics.outlier_loss_ratio(prepared.returns(), quantile=quantile)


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
    return core_metrics.common_sense_ratio(prepared.returns(), zero_loss=zero_loss)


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
    return core_metrics.cpc_index(prepared.returns(), zero_loss=zero_loss)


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
    return core_metrics.recovery_factor(prepared.returns(), _aggregate_rf(prepared, rf))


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
    return core_metrics.ulcer_index(prepared.returns())


def pain_index(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
) -> float:
    """Return the Pain Index."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.pain_index(prepared.returns())


def pain_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    cagr_basis: core_metrics.CagrBasis = "calendar",
    drawdown_baseline: core_drawdown.BaselinePolicy = "explicit",
    compounded: bool = True,
) -> float:
    """Return the Pain Ratio (CAGR divided by the Pain Index)."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.pain_ratio(
        prepared.values,
        prepared.dates,
        kind=prepared.kind,
        annualization=prepared.annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
        compounded=compounded,
    )


def sterling_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    cagr_basis: core_metrics.CagrBasis = "calendar",
    drawdown_baseline: core_drawdown.BaselinePolicy = "explicit",
    compounded: bool = True,
    largest_drawdowns: int = 3,
    adjustment: float = 0.1,
) -> float:
    """Return the Sterling Ratio (CAGR over average largest drawdown plus adjustment)."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.sterling_ratio(
        prepared.values,
        prepared.dates,
        kind=prepared.kind,
        annualization=prepared.annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
        compounded=compounded,
        largest_drawdowns=largest_drawdowns,
        adjustment=adjustment,
    )


def burke_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    cagr_basis: core_metrics.CagrBasis = "calendar",
    drawdown_baseline: core_drawdown.BaselinePolicy = "explicit",
    compounded: bool = True,
    modified: bool = True,
) -> float:
    """Return the (modified by default) Burke Ratio."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return core_metrics.burke_ratio(
        prepared.values,
        prepared.dates,
        kind=prepared.kind,
        annualization=prepared.annualization,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
        compounded=compounded,
        modified=modified,
    )


def kappa_ratio(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    rf: float | object | None = None,
    name: str | None = None,
    order: float = 3.0,
    annualize: bool = True,
) -> float:
    """Return the Kappa Ratio (order 3 by default; order 2 is the Sortino ratio)."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=rf, name=name)
    return core_metrics.kappa_ratio(
        prepared.returns(),
        prepared.rf,
        annualization=prepared.annualization,
        order=order,
        annualize=annualize,
    )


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
    return core_metrics.serenity_index(prepared.returns(), _aggregate_rf(prepared, rf))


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
        prepared.returns(),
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
        prepared.returns(),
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
        prepared.prices(),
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
        prepared.returns(),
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
    return core_metrics.avg_nonzero_return(prepared.returns())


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
    return core_metrics.profit_ratio(prepared.returns())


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
    return core_metrics.risk_return_ratio(prepared.returns())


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
    return core_metrics.ulcer_performance_index(prepared.returns(), _aggregate_rf(prepared, rf))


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
        prepared.returns(),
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
    return core_metrics.kelly_criterion(prepared.returns())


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
    return core_metrics.risk_of_ruin(prepared.returns())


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
    return float(core_metrics.consecutive_wins(prepared.returns()))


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
    return float(core_metrics.consecutive_losses(prepared.returns()))


def _freeze_period_series(series: core_periods.PeriodSeries) -> core_periods.PeriodSeries:
    """Freeze a period series' arrays before returning it to callers."""
    series.values.setflags(write=False)
    series.dates.setflags(write=False)
    series.codes.setflags(write=False)
    return series


def period_returns(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    freq: Frequency = "month",
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
    drop_first: bool = False,
) -> core_periods.PeriodSeries:
    """Return calendar-period aggregated returns sampled at period ends."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return _freeze_period_series(
        core_periods.grouped_returns(
            prepared.returns(),
            prepared.dates,
            freq,
            compounded=compounded,
            nan_policy=nan_policy,
            drop_first=drop_first,
        )
    )


def monthly_returns(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
    drop_first: bool = False,
) -> core_periods.PeriodSeries:
    """Return calendar-month aggregated returns sampled at month ends."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return _freeze_period_series(
        core_periods.monthly_returns(
            prepared.returns(),
            prepared.dates,
            compounded=compounded,
            nan_policy=nan_policy,
            drop_first=drop_first,
        )
    )


def yearly_returns(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
    drop_first: bool = False,
) -> core_periods.PeriodSeries:
    """Return calendar-year aggregated returns sampled at year ends."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    return _freeze_period_series(
        core_periods.yearly_returns(
            prepared.returns(),
            prepared.dates,
            compounded=compounded,
            nan_policy=nan_policy,
            drop_first=drop_first,
        )
    )


def return_table(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    compounded: bool = True,
    nan_policy: NanPolicy = "skip",
) -> core_periods.ReturnTable:
    """Return the year-by-month return table with YTD totals."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    table = core_periods.return_table(
        prepared.returns(),
        prepared.dates,
        compounded=compounded,
        nan_policy=nan_policy,
    )
    table.years.setflags(write=False)
    table.months.setflags(write=False)
    table.ytd.setflags(write=False)
    return table


def lookback_returns(
    data: object,
    dates: object | None = None,
    *,
    kind: str = "auto",
    annualization: float | None = None,
    name: str | None = None,
    months: tuple[int, ...] = (1, 3, 6, 12),
    mode: LookbackMode = "calendar",
) -> core_periods.LookbackReturns:
    """Return trailing lookback returns over the given month lengths."""
    prepared = _resolve(data, dates, kind=kind, annualization=annualization, rf=None, name=name)
    result = core_periods.lookback_returns(
        prepared.prices(),
        prepared.dates,
        months=months,
        mode=mode,
        annualization=prepared.annualization,
    )
    result.values.setflags(write=False)
    return result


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
        prepared.prices(),
        prepared.dates,
        baseline=baseline,
        episode_policy=episode_policy,
        include_clean_depth=include_clean_depth,
        from_returns=prepared.kind == "returns",
    )
    observed = result.series[~np.isnan(result.series)]
    maximum = float(observed.min()) if observed.size else float("nan")
    result.series.setflags(write=False)
    result.dates.setflags(write=False)
    return Drawdown(
        series=result.series,
        dates=result.dates,
        episodes=result.episodes,
        max_drawdown=maximum,
    )
