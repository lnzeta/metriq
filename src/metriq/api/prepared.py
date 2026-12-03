"""Immutable prepared series plus convenience methods.

The module-level functions in :mod:`metriq.api.functions` are canonical;
every method here delegates to them so both entry points share one
implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from metriq.core.returns import simple_returns, to_prices
from metriq.core.types import (
    DateArray,
    FloatArray,
    Kind,
    as_datetime64_ns,
    as_float64_1d,
    as_kind,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from metriq.api.benchmark import BenchmarkMetrics
    from metriq.api.drawdown import Drawdown
    from metriq.core.dates import Frequency
    from metriq.core.drawdown import BaselinePolicy, EpisodePolicy
    from metriq.core.inference import MinimumTrackRecordLength, SharpeConfidenceInterval
    from metriq.core.metrics import (
        CagrBasis,
        CvarMethod,
        WinRateDenominator,
        ZeroLoss,
        ZeroRisk,
    )

type RfValue = float | FloatArray

_DEFAULT_ANNUALIZATION = 252.0


def _normalize_rf(rf: object, n_obs: int) -> RfValue:
    """Validate and freeze a scalar or per-period risk-free rate."""
    if np.isscalar(rf):
        scalar = float(np.asarray(rf, dtype=np.float64).item())
        if not np.isfinite(scalar):
            msg = f"rf must be finite, got {scalar}"
            raise ValueError(msg)
        return scalar
    array = np.array(
        as_float64_1d(rf, name="rf", allow_empty=True),
        dtype=np.float64,
        copy=True,
        order="C",
    )
    if array.size != n_obs:
        msg = f"rf length {array.size} does not match values length {n_obs}"
        raise ValueError(msg)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True, eq=False)
class Prepared:
    """A validated series and the facts needed to compute metrics on it.

    Build instances with :func:`metriq.prepare` instead of calling the
    constructor directly.  ``values`` keeps the caller's original semantics
    (prices or returns); ``prices`` and ``returns`` are aligned views derived
    once during construction.

    Args:
        values: Price levels or simple returns.
        dates: Strictly increasing, timezone-free dates.
        kind: ``"prices"`` or ``"returns"``.
        annualization: Periods per year.
        rf: Annualized scalar risk-free rate or a per-period rate series.
        name: Optional series label.

    Raises:
        ValueError: If any preparation fact is invalid.
        TypeError: If an array has an unsupported dtype.
    """

    values: FloatArray
    dates: DateArray
    kind: Kind
    annualization: float = _DEFAULT_ANNUALIZATION
    rf: RfValue = 0.0
    name: str | None = None
    _prices: FloatArray = field(init=False, repr=False)
    _returns: FloatArray = field(init=False, repr=False)
    _cache: dict[str, object] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate, derive the aligned views, and freeze every array."""
        values = np.array(
            as_float64_1d(self.values, name="values"),
            dtype=np.float64,
            copy=True,
            order="C",
        )
        dates = np.array(
            as_datetime64_ns(self.dates, n_obs=values.size),
            copy=True,
            order="C",
        )
        kind = as_kind(self.kind)
        annualization = float(self.annualization)
        if not np.isfinite(annualization) or annualization <= 0:
            msg = f"annualization must be finite and positive, got {annualization}"
            raise ValueError(msg)
        risk_free = _normalize_rf(self.rf, values.size)
        if self.name is not None and not isinstance(self.name, str):
            msg = f"name must be a string or None, got {type(self.name)!r}"
            raise TypeError(msg)
        if kind == "prices":
            prices = values
            returns = simple_returns(values)
        else:
            prices = to_prices(values, start=1.0, nan_policy="zero")
            returns = values
        values.setflags(write=False)
        dates.setflags(write=False)
        prices.setflags(write=False)
        returns.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "annualization", annualization)
        object.__setattr__(self, "rf", risk_free)
        object.__setattr__(self, "_prices", prices)
        object.__setattr__(self, "_returns", returns)

    @property
    def prices(self) -> FloatArray:
        """Price levels, derived from returns with a 1.0 starting level."""
        return self._prices

    @property
    def returns(self) -> FloatArray:
        """Per-period simple returns; the first value is NaN for prices input."""
        return self._returns

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return int(self.values.size)

    def __len__(self) -> int:
        """Return the number of observations."""
        return self.n_obs

    def cagr(self, *, basis: CagrBasis = "calendar") -> float:
        """Return the compound annual growth rate."""
        from metriq.api.functions import cagr  # noqa: PLC0415

        return cagr(self, basis=basis)

    def mean(self, *, annualize: bool = True) -> float:
        """Return the arithmetic mean return."""
        from metriq.api.functions import mean  # noqa: PLC0415

        return mean(self, annualize=annualize)

    def volatility(self, *, annualize: bool = True) -> float:
        """Return the annualized sample volatility."""
        from metriq.api.functions import volatility  # noqa: PLC0415

        return volatility(self, annualize=annualize)

    def sharpe(
        self,
        rf: float | object | None = None,
        *,
        annualize: bool = True,
        drop_first_excess: bool = False,
        zero_risk: ZeroRisk = "nan",
    ) -> float:
        """Return the Sharpe ratio using this series' risk-free rate by default."""
        from metriq.api.functions import sharpe  # noqa: PLC0415

        return sharpe(
            self,
            rf=rf,
            annualize=annualize,
            drop_first_excess=drop_first_excess,
            zero_risk=zero_risk,
        )

    def sortino(
        self,
        rf: float | object | None = None,
        *,
        annualize: bool = True,
        drop_first_excess: bool = False,
        zero_risk: ZeroRisk = "nan",
    ) -> float:
        """Return the Sortino ratio using this series' risk-free rate by default."""
        from metriq.api.functions import sortino  # noqa: PLC0415

        return sortino(
            self,
            rf=rf,
            annualize=annualize,
            drop_first_excess=drop_first_excess,
            zero_risk=zero_risk,
        )

    def calmar(
        self,
        *,
        cagr_basis: CagrBasis = "calendar",
        drawdown_baseline: BaselinePolicy = "running_max",
    ) -> float:
        """Return the Calmar ratio."""
        from metriq.api.functions import calmar  # noqa: PLC0415

        return calmar(self, cagr_basis=cagr_basis, drawdown_baseline=drawdown_baseline)

    def max_drawdown(self, *, baseline: BaselinePolicy = "running_max") -> float:
        """Return the maximum drawdown as a negative fraction."""
        from metriq.api.functions import max_drawdown  # noqa: PLC0415

        return max_drawdown(self, baseline=baseline)

    def total_return(self, *, compounded: bool = True) -> float:
        """Return the total return over the observed sample."""
        from metriq.api.functions import total_return  # noqa: PLC0415

        return total_return(self, compounded=compounded)

    def skew(self) -> float:
        """Return the unbiased Fisher skewness of returns."""
        from metriq.api.functions import skew  # noqa: PLC0415

        return skew(self)

    def kurtosis(self) -> float:
        """Return the unbiased Fisher excess kurtosis of returns."""
        from metriq.api.functions import kurtosis  # noqa: PLC0415

        return kurtosis(self)

    def best(self, *, freq: Frequency | None = None, compounded: bool = True) -> float:
        """Return the best return, optionally within calendar periods."""
        from metriq.api.functions import best  # noqa: PLC0415

        return best(self, freq=freq, compounded=compounded)

    def worst(self, *, freq: Frequency | None = None, compounded: bool = True) -> float:
        """Return the worst return, optionally within calendar periods."""
        from metriq.api.functions import worst  # noqa: PLC0415

        return worst(self, freq=freq, compounded=compounded)

    def win_rate(self, *, freq: Frequency | None = None, compounded: bool = True) -> float:
        """Return the share of positive non-zero returns."""
        from metriq.api.functions import win_rate  # noqa: PLC0415

        return win_rate(self, freq=freq, compounded=compounded)

    def profit_factor(self) -> float:
        """Return gross wins divided by gross losses."""
        from metriq.api.functions import profit_factor  # noqa: PLC0415

        return profit_factor(self)

    def var(self, *, sigma: float = 1.0, confidence: float = 0.95) -> float:
        """Return parametric normal Value at Risk."""
        from metriq.api.functions import var  # noqa: PLC0415

        return var(self, sigma=sigma, confidence=confidence)

    def cvar(
        self,
        *,
        sigma: float = 1.0,
        confidence: float = 0.95,
        method: CvarMethod = "normal",
    ) -> float:
        """Return Conditional Value at Risk (expected shortfall)."""
        from metriq.api.functions import cvar  # noqa: PLC0415

        return cvar(self, sigma=sigma, confidence=confidence, method=method)

    def drawdown(
        self,
        *,
        baseline: BaselinePolicy = "running_max",
        episode_policy: EpisodePolicy = "recovery",
        include_clean_depth: bool = False,
    ) -> Drawdown:
        """Return the drawdown series and its episodes."""
        from metriq.api.functions import drawdown  # noqa: PLC0415

        return drawdown(
            self,
            baseline=baseline,
            episode_policy=episode_policy,
            include_clean_depth=include_clean_depth,
        )

    def downside_risk(
        self,
        *,
        required_return: float = 0.0,
        annualize: bool = True,
    ) -> float:
        """Return the downside deviation below a required return."""
        from metriq.api.functions import downside_risk  # noqa: PLC0415

        return downside_risk(
            self,
            required_return=required_return,
            annualize=annualize,
        )

    def stability(self) -> float:
        """Return the R-squared of cumulative log returns against time."""
        from metriq.api.functions import stability  # noqa: PLC0415

        return stability(self)

    def evar(self, *, beta: float = 0.95, sample_weight: object | None = None) -> float:
        """Return the entropic value at risk."""
        from metriq.api.functions import evar  # noqa: PLC0415

        return evar(self, beta=beta, sample_weight=sample_weight)

    def edar(
        self,
        *,
        beta: float = 0.95,
        sample_weight: object | None = None,
        drawdown_baseline: BaselinePolicy = "explicit",
    ) -> float:
        """Return the entropic drawdown at risk."""
        from metriq.api.functions import edar  # noqa: PLC0415

        return edar(
            self,
            beta=beta,
            sample_weight=sample_weight,
            drawdown_baseline=drawdown_baseline,
        )

    def dar(
        self,
        *,
        beta: float = 0.95,
        sample_weight: object | None = None,
        drawdown_baseline: BaselinePolicy = "explicit",
    ) -> float:
        """Return the drawdown at risk."""
        from metriq.api.functions import dar  # noqa: PLC0415

        return dar(
            self,
            beta=beta,
            sample_weight=sample_weight,
            drawdown_baseline=drawdown_baseline,
        )

    def cdar(
        self,
        *,
        beta: float = 0.95,
        sample_weight: object | None = None,
        drawdown_baseline: BaselinePolicy = "explicit",
    ) -> float:
        """Return the conditional drawdown at risk."""
        from metriq.api.functions import cdar  # noqa: PLC0415

        return cdar(
            self,
            beta=beta,
            sample_weight=sample_weight,
            drawdown_baseline=drawdown_baseline,
        )

    def gini(self) -> float:
        """Return the Gini mean difference."""
        from metriq.api.functions import gini  # noqa: PLC0415

        return gini(self)

    def mad(self, *, sample_weight: object | None = None) -> float:
        """Return the mean absolute deviation."""
        from metriq.api.functions import mad  # noqa: PLC0415

        return mad(self, sample_weight=sample_weight)

    def entropic_risk(
        self,
        *,
        theta: float = 1.0,
        sample_weight: object | None = None,
    ) -> float:
        """Return the entropic risk measure."""
        from metriq.api.functions import entropic_risk  # noqa: PLC0415

        return entropic_risk(self, theta=theta, sample_weight=sample_weight)

    def first_lower_partial_moment(
        self,
        *,
        threshold: float = 0.0,
        sample_weight: object | None = None,
    ) -> float:
        """Return the first lower partial moment."""
        from metriq.api.functions import first_lower_partial_moment  # noqa: PLC0415

        return first_lower_partial_moment(
            self,
            threshold=threshold,
            sample_weight=sample_weight,
        )

    def fourth_lower_partial_moment(
        self,
        *,
        threshold: float = 0.0,
        sample_weight: object | None = None,
    ) -> float:
        """Return the fourth lower partial moment."""
        from metriq.api.functions import fourth_lower_partial_moment  # noqa: PLC0415

        return fourth_lower_partial_moment(
            self,
            threshold=threshold,
            sample_weight=sample_weight,
        )

    def adjusted_sortino(
        self,
        rf: float | object | None = None,
        *,
        annualize: bool = True,
        smart: bool = False,
        smart_penalty: float | None = None,
    ) -> float:
        """Return the adjusted Sortino ratio."""
        from metriq.api.functions import adjusted_sortino  # noqa: PLC0415

        return adjusted_sortino(
            self,
            rf=rf,
            annualize=annualize,
            smart=smart,
            smart_penalty=smart_penalty,
        )

    def omega(self, *, required_return: float = 0.0) -> float:
        """Return the Omega ratio."""
        from metriq.api.functions import omega  # noqa: PLC0415

        return omega(self, required_return=required_return)

    def gain_to_pain_ratio(self, *, freq: Frequency | None = None) -> float:
        """Return Schwager's gain-to-pain ratio."""
        from metriq.api.functions import gain_to_pain_ratio  # noqa: PLC0415

        return gain_to_pain_ratio(self, freq=freq)

    def avg_up_return(self) -> float:
        """Return the mean positive return."""
        from metriq.api.functions import avg_up_return  # noqa: PLC0415

        return avg_up_return(self)

    def avg_down_return(self) -> float:
        """Return the mean non-positive return."""
        from metriq.api.functions import avg_down_return  # noqa: PLC0415

        return avg_down_return(self)

    def positive_share(self, *, exclude_first: bool = False) -> float:
        """Return the share of positive observations."""
        from metriq.api.functions import positive_share  # noqa: PLC0415

        return positive_share(self, exclude_first=exclude_first)

    def win_year_rate(
        self,
        *,
        exclude_first: bool = False,
        denominator: WinRateDenominator = "observed",
        compounded: bool = True,
    ) -> float:
        """Return the share of positive calendar-year returns."""
        from metriq.api.functions import win_year_rate  # noqa: PLC0415

        return win_year_rate(
            self,
            exclude_first=exclude_first,
            denominator=denominator,
            compounded=compounded,
        )

    def twelve_month_win_rate(self, *, resampled: bool = False) -> float:
        """Return the share of positive rolling twelve-month returns."""
        from metriq.api.functions import twelve_month_win_rate  # noqa: PLC0415

        return twelve_month_win_rate(self, resampled=resampled)

    def autocorr_penalty(self) -> float:
        """Return the autocorrelation penalty factor."""
        from metriq.api.functions import autocorr_penalty  # noqa: PLC0415

        return autocorr_penalty(self)

    def exposure(self) -> float:
        """Return the share of periods with a non-zero return."""
        from metriq.api.functions import exposure  # noqa: PLC0415

        return exposure(self)

    def avg_win_return(
        self,
        *,
        freq: Frequency | None = None,
        compounded: bool = True,
    ) -> float:
        """Return the mean strictly positive return."""
        from metriq.api.functions import avg_win_return  # noqa: PLC0415

        return avg_win_return(self, freq=freq, compounded=compounded)

    def avg_loss_return(
        self,
        *,
        freq: Frequency | None = None,
        compounded: bool = True,
    ) -> float:
        """Return the mean strictly negative return."""
        from metriq.api.functions import avg_loss_return  # noqa: PLC0415

        return avg_loss_return(self, freq=freq, compounded=compounded)

    def payoff_ratio(self) -> float:
        """Return the average win over the absolute average loss."""
        from metriq.api.functions import payoff_ratio  # noqa: PLC0415

        return payoff_ratio(self)

    def win_loss_ratio(self) -> float:
        """Return the win-loss ratio."""
        from metriq.api.functions import win_loss_ratio  # noqa: PLC0415

        return win_loss_ratio(self)

    def tail_ratio(self, *, cutoff: float = 0.95) -> float:
        """Return the upper-tail to lower-tail ratio."""
        from metriq.api.functions import tail_ratio  # noqa: PLC0415

        return tail_ratio(self, cutoff=cutoff)

    def outlier_win_ratio(self, *, quantile: float = 0.99) -> float:
        """Return the upper-outlier ratio."""
        from metriq.api.functions import outlier_win_ratio  # noqa: PLC0415

        return outlier_win_ratio(self, quantile=quantile)

    def outlier_loss_ratio(self, *, quantile: float = 0.01) -> float:
        """Return the lower-outlier ratio."""
        from metriq.api.functions import outlier_loss_ratio  # noqa: PLC0415

        return outlier_loss_ratio(self, quantile=quantile)

    def common_sense_ratio(self, *, zero_loss: ZeroLoss = "inf") -> float:
        """Return the common-sense ratio."""
        from metriq.api.functions import common_sense_ratio  # noqa: PLC0415

        return common_sense_ratio(self, zero_loss=zero_loss)

    def cpc_index(self, *, zero_loss: ZeroLoss = "inf") -> float:
        """Return the CPC index."""
        from metriq.api.functions import cpc_index  # noqa: PLC0415

        return cpc_index(self, zero_loss=zero_loss)

    def recovery_factor(self, rf: float | object | None = None) -> float:
        """Return the recovery factor."""
        from metriq.api.functions import recovery_factor  # noqa: PLC0415

        return recovery_factor(self, rf=rf)

    def ulcer_index(self) -> float:
        """Return the Ulcer Index."""
        from metriq.api.functions import ulcer_index  # noqa: PLC0415

        return ulcer_index(self)

    def serenity_index(self, rf: float | object | None = None) -> float:
        """Return the Serenity Index."""
        from metriq.api.functions import serenity_index  # noqa: PLC0415

        return serenity_index(self, rf=rf)

    def window_return(
        self,
        *,
        months: int | None = None,
        since: Literal["month", "year"] | None = None,
        compounded: bool = True,
    ) -> float:
        """Return the return over a trailing calendar window."""
        from metriq.api.functions import window_return  # noqa: PLC0415

        return window_return(self, months=months, since=since, compounded=compounded)

    def window_cagr(self, *, months: int | None = None, compounded: bool = True) -> float:
        """Return the CAGR over a trailing calendar-month window."""
        from metriq.api.functions import window_cagr  # noqa: PLC0415

        return window_cagr(self, months=months, compounded=compounded)

    def anchored_cagr(self, *, years: int = 1) -> float:
        """Return a CAGR from a calendar anchor to the last price."""
        from metriq.api.functions import anchored_cagr  # noqa: PLC0415

        return anchored_cagr(self, years=years)

    def expected_return(
        self,
        *,
        freq: Frequency | None = None,
        compounded: bool = True,
    ) -> float:
        """Return the geometric mean return per period."""
        from metriq.api.functions import expected_return  # noqa: PLC0415

        return expected_return(self, freq=freq, compounded=compounded)

    def avg_nonzero_return(self) -> float:
        """Return the mean return excluding exact zeros."""
        from metriq.api.functions import avg_nonzero_return  # noqa: PLC0415

        return avg_nonzero_return(self)

    def profit_ratio(self) -> float:
        """Return the profit ratio."""
        from metriq.api.functions import profit_ratio  # noqa: PLC0415

        return profit_ratio(self)

    def risk_return_ratio(self) -> float:
        """Return the mean return over sample volatility."""
        from metriq.api.functions import risk_return_ratio  # noqa: PLC0415

        return risk_return_ratio(self)

    def ulcer_performance_index(self, rf: float | object | None = None) -> float:
        """Return the Ulcer Performance Index."""
        from metriq.api.functions import ulcer_performance_index  # noqa: PLC0415

        return ulcer_performance_index(self, rf=rf)

    def risk_adjusted_return(
        self,
        rf: float | object | None = None,
        *,
        cagr_periods: float | None = None,
        compounded: bool = True,
    ) -> float:
        """Return the CAGR of excess returns divided by exposure."""
        from metriq.api.functions import risk_adjusted_return  # noqa: PLC0415

        return risk_adjusted_return(
            self,
            rf=rf,
            cagr_periods=cagr_periods,
            compounded=compounded,
        )

    def kelly_criterion(self) -> float:
        """Return the fixed-odds Kelly fraction."""
        from metriq.api.functions import kelly_criterion  # noqa: PLC0415

        return kelly_criterion(self)

    def risk_of_ruin(self) -> float:
        """Return the gambler's-ruin probability."""
        from metriq.api.functions import risk_of_ruin  # noqa: PLC0415

        return risk_of_ruin(self)

    def consecutive_wins(self) -> float:
        """Return the longest run of strictly positive returns."""
        from metriq.api.functions import consecutive_wins  # noqa: PLC0415

        return consecutive_wins(self)

    def consecutive_losses(self) -> float:
        """Return the longest run of strictly negative returns."""
        from metriq.api.functions import consecutive_losses  # noqa: PLC0415

        return consecutive_losses(self)

    def probabilistic_sharpe_ratio(self, *, risk_free_rate: float = 0.0) -> float:
        """Return the probabilistic Sharpe ratio against a zero benchmark."""
        from metriq.api.functions import probabilistic_sharpe_ratio  # noqa: PLC0415

        return probabilistic_sharpe_ratio(self, risk_free_rate=risk_free_rate)

    def minimum_track_record_length(
        self,
        *,
        benchmark_sharpe: float = 0.0,
        confidence: float = 0.95,
        risk_free_rate: float = 0.0,
        include_skewness: bool = True,
        include_kurtosis: bool = True,
    ) -> MinimumTrackRecordLength:
        """Return the minimum track record length for a Sharpe ratio."""
        from metriq.api.functions import minimum_track_record_length  # noqa: PLC0415

        return minimum_track_record_length(
            self,
            benchmark_sharpe=benchmark_sharpe,
            confidence=confidence,
            risk_free_rate=risk_free_rate,
            include_skewness=include_skewness,
            include_kurtosis=include_kurtosis,
        )

    def min_trl(
        self,
        *,
        benchmark_sharpe: float = 0.0,
        confidence: float = 0.95,
        risk_free_rate: float = 0.0,
        include_skewness: bool = True,
        include_kurtosis: bool = True,
    ) -> MinimumTrackRecordLength:
        """Alias for :meth:`minimum_track_record_length`."""
        return self.minimum_track_record_length(
            benchmark_sharpe=benchmark_sharpe,
            confidence=confidence,
            risk_free_rate=risk_free_rate,
            include_skewness=include_skewness,
            include_kurtosis=include_kurtosis,
        )

    def sharpe_confidence_interval(
        self,
        *,
        method: str = "iid_normal",
        confidence: float = 0.95,
        n_lags: int | None = None,
        risk_free: float = 0.0,
        null_sharpe: float = 0.0,
    ) -> SharpeConfidenceInterval:
        """Return a confidence interval for the annualized Sharpe ratio."""
        from metriq.api.functions import sharpe_confidence_interval  # noqa: PLC0415

        return sharpe_confidence_interval(
            self,
            method=method,
            confidence=confidence,
            n_lags=n_lags,
            risk_free=risk_free,
            null_sharpe=null_sharpe,
        )

    def compare(
        self,
        benchmark: object,
        *,
        benchmark_dates: object | None = None,
        benchmark_kind: str = "returns",
    ) -> BenchmarkMetrics:
        """Return a benchmark-relative metric namespace aligned on common dates."""
        from metriq.api.benchmark import BenchmarkMetrics  # noqa: PLC0415
        from metriq.api.prepare import prepare  # noqa: PLC0415

        if isinstance(benchmark, Prepared):
            benchmark_prepared = benchmark
        elif benchmark_dates is None:
            try:
                benchmark_prepared = prepare(benchmark, kind=benchmark_kind)
            except ValueError as exc:
                if "dates are required" not in str(exc):
                    raise
                benchmark_prepared = prepare(
                    benchmark,
                    dates=self.dates,
                    kind=benchmark_kind,
                )
        else:
            benchmark_prepared = prepare(
                benchmark,
                dates=benchmark_dates,
                kind=benchmark_kind,
            )
        return BenchmarkMetrics(self, benchmark_prepared)

    def metrics(self, names: Iterable[str] | None = None) -> dict[str, float]:
        """Return scalar metrics as a mapping in the requested order."""
        from metriq.api.namespace import Metrics  # noqa: PLC0415

        return Metrics(self, values=self._metric_values()).select(names)

    def _metric_values(self) -> dict[str, float]:
        """Return the scalar metric values memoized on this prepared series."""
        return cast("dict[str, float]", self._cache.setdefault("metrics", {}))
