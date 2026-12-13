"""Validated series object, inputs view, and metric result.

The public surface is the :func:`metriq.metrics` factory and the methods of
:class:`Metrics`; result types are :class:`Inputs`, :class:`MetricsResult`,
and :class:`~metriq.api.benchmark.BenchmarkMetrics`.
"""

from __future__ import annotations

import functools
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from metriq.api.registry import METRIC_SPECS
from metriq.core import returns as core_returns
from metriq.core.returns import simple_returns, to_prices
from metriq.core.types import (
    DateArray,
    FloatArray,
    Kind,
    as_datetime64_ns,
    as_float64_1d,
    as_kind,
    as_scalar_float,
    detect_kind,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from metriq.api.benchmark import BenchmarkMetrics
    from metriq.api.drawdown import Drawdown
    from metriq.core.dates import Frequency
    from metriq.core.drawdown import BaselinePolicy, EpisodePolicy
    from metriq.core.inference import (
        MinimumTrackRecordLength,
        SharpeConfidenceInterval,
        SharpeDifferenceTest,
    )
    from metriq.core.metrics import (
        CagrBasis,
        CvarMethod,
        WinRateDenominator,
        ZeroLoss,
        ZeroRisk,
    )
    from metriq.core.periods import (
        LookbackMode,
        LookbackReturns,
        NanPolicy,
        PeriodSeries,
        ReturnTable,
    )

type RfValue = float | FloatArray

_DEFAULT_ANNUALIZATION = 252.0
METRIC_FUNCTIONS = {spec.name: spec.function for spec in METRIC_SPECS}
METRIC_NAMES = tuple(METRIC_FUNCTIONS)


def _normalize_rf(rf: object, n_obs: int) -> RfValue:
    """Validate and freeze a scalar or per-period risk-free rate."""
    if np.isscalar(rf) or (isinstance(rf, np.ndarray) and rf.ndim == 0):
        scalar = as_scalar_float(rf, name="rf")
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


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Metrics:
    """A validated series and the facts needed to compute metrics on it.

    Build instances with :func:`metriq.metrics`.  The direct constructor is
    not part of the public surface.  ``values`` keeps the caller's original
    semantics (prices or returns); the priced and return views are derived
    once during construction and exposed through :meth:`inputs`.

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

    @classmethod
    def _create(
        cls,
        values: object,
        dates: object,
        kind: object,
        *,
        annualization: float = _DEFAULT_ANNUALIZATION,
        rf: object = 0.0,
        name: str | None = None,
    ) -> Metrics:
        """Build a validated instance; used only by :func:`metriq.metrics`."""
        instance = cls.__new__(cls)
        object.__setattr__(instance, "values", values)
        object.__setattr__(instance, "dates", dates)
        object.__setattr__(instance, "kind", kind)
        object.__setattr__(instance, "annualization", annualization)
        object.__setattr__(instance, "rf", rf)
        object.__setattr__(instance, "name", name)
        object.__setattr__(instance, "_prices", values)
        object.__setattr__(instance, "_returns", values)
        object.__setattr__(instance, "_cache", {})
        instance.__post_init__()
        return instance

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
        annualization = as_scalar_float(self.annualization, name="annualization")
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
    def n_obs(self) -> int:
        """Number of observations."""
        return int(self.values.size)

    def __len__(self) -> int:
        """Return the number of observations."""
        return self.n_obs

    def prices(self) -> FloatArray:
        """Return the canonical price path."""
        return self._prices

    def returns(self) -> FloatArray:
        """Return per-period simple returns; the first value is NaN for prices."""
        return self._returns

    def excess_returns(
        self,
        rf: float | object | None = None,
        *,
        drop_first: bool = False,
    ) -> FloatArray:
        """Return returns minus the risk-free rate."""
        value = self.rf if rf is None else rf
        if np.isscalar(value):
            rate = float(np.asarray(value, dtype=np.float64).item())
            key = f"_excess:{drop_first}:{rate}"
        elif value is self.rf:
            rate = value
            key = f"_excess:rf:{drop_first}"
        else:
            rate = value
            key = ""
        if key:
            cached = self._cache.get(key)
            if cached is not None:
                return cast("FloatArray", cached)
        result = core_returns.excess_returns(
            self._returns,
            rate,
            annualization=self.annualization,
            drop_first=drop_first,
        )
        result.setflags(write=False)
        if key:
            self._cache[key] = result
        return result

    def compute(self, *, eager: bool = False) -> MetricsResult:
        """Return a lazy (default) or eagerly populated metric result."""
        return MetricsResult(self, eager=eager)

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

        key = f"_drawdown:{baseline}:{episode_policy}:{include_clean_depth}"
        cached = self._cache.get(key)
        if cached is not None:
            return cast("Drawdown", cached)
        computed = drawdown(
            self,
            baseline=baseline,
            episode_policy=episode_policy,
            include_clean_depth=include_clean_depth,
        )
        self._cache[key] = computed
        return computed

    def period_returns(
        self,
        freq: Frequency = "month",
        *,
        compounded: bool = True,
        nan_policy: NanPolicy = "skip",
        drop_first: bool = False,
    ) -> PeriodSeries:
        """Return calendar-period aggregated returns sampled at period ends."""
        from metriq.api.functions import period_returns  # noqa: PLC0415

        return period_returns(
            self,
            freq=freq,
            compounded=compounded,
            nan_policy=nan_policy,
            drop_first=drop_first,
        )

    def monthly_returns(
        self,
        *,
        compounded: bool = True,
        nan_policy: NanPolicy = "skip",
        drop_first: bool = False,
    ) -> PeriodSeries:
        """Return calendar-month aggregated returns sampled at month ends."""
        from metriq.api.functions import monthly_returns  # noqa: PLC0415

        return monthly_returns(
            self,
            compounded=compounded,
            nan_policy=nan_policy,
            drop_first=drop_first,
        )

    def yearly_returns(
        self,
        *,
        compounded: bool = True,
        nan_policy: NanPolicy = "skip",
        drop_first: bool = False,
    ) -> PeriodSeries:
        """Return calendar-year aggregated returns sampled at year ends."""
        from metriq.api.functions import yearly_returns  # noqa: PLC0415

        return yearly_returns(
            self,
            compounded=compounded,
            nan_policy=nan_policy,
            drop_first=drop_first,
        )

    def return_table(
        self,
        *,
        compounded: bool = True,
        nan_policy: NanPolicy = "skip",
    ) -> ReturnTable:
        """Return the year-by-month return table with YTD totals."""
        from metriq.api.functions import return_table  # noqa: PLC0415

        return return_table(self, compounded=compounded, nan_policy=nan_policy)

    def lookback_returns(
        self,
        months: tuple[int, ...] = (1, 3, 6, 12),
        *,
        mode: LookbackMode = "calendar",
    ) -> LookbackReturns:
        """Return trailing lookback returns over the given month lengths."""
        from metriq.api.functions import lookback_returns  # noqa: PLC0415

        return lookback_returns(self, months=months, mode=mode)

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

    def pain_index(self) -> float:
        """Return the Pain Index (mean absolute drawdown)."""
        from metriq.api.functions import pain_index  # noqa: PLC0415

        return pain_index(self)

    def pain_ratio(
        self,
        *,
        cagr_basis: CagrBasis = "calendar",
        drawdown_baseline: BaselinePolicy = "explicit",
    ) -> float:
        """Return the Pain Ratio (CAGR divided by the Pain Index)."""
        from metriq.api.functions import pain_ratio  # noqa: PLC0415

        return pain_ratio(self, cagr_basis=cagr_basis, drawdown_baseline=drawdown_baseline)

    def sterling_ratio(
        self,
        *,
        cagr_basis: CagrBasis = "calendar",
        drawdown_baseline: BaselinePolicy = "explicit",
        largest_drawdowns: int = 3,
        adjustment: float = 0.1,
    ) -> float:
        """Return the Sterling Ratio."""
        from metriq.api.functions import sterling_ratio  # noqa: PLC0415

        return sterling_ratio(
            self,
            cagr_basis=cagr_basis,
            drawdown_baseline=drawdown_baseline,
            largest_drawdowns=largest_drawdowns,
            adjustment=adjustment,
        )

    def burke_ratio(
        self,
        *,
        cagr_basis: CagrBasis = "calendar",
        drawdown_baseline: BaselinePolicy = "explicit",
        modified: bool = True,
    ) -> float:
        """Return the (modified by default) Burke Ratio."""
        from metriq.api.functions import burke_ratio  # noqa: PLC0415

        return burke_ratio(
            self,
            cagr_basis=cagr_basis,
            drawdown_baseline=drawdown_baseline,
            modified=modified,
        )

    def kappa_ratio(
        self, rf: float | object | None = None, *, order: float = 3.0, annualize: bool = True
    ) -> float:
        """Return the Kappa Ratio (order 2 is the Sortino ratio)."""
        from metriq.api.functions import kappa_ratio  # noqa: PLC0415

        return kappa_ratio(self, rf=rf, order=order, annualize=annualize)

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

    def probabilistic_sharpe_ratio(self, *, risk_free_rate: float | None = None) -> float:
        """Return the probabilistic Sharpe ratio against a zero benchmark."""
        from metriq.api.functions import probabilistic_sharpe_ratio  # noqa: PLC0415

        return probabilistic_sharpe_ratio(self, risk_free_rate=risk_free_rate)

    def minimum_track_record_length(
        self,
        *,
        benchmark_sharpe: float = 0.0,
        confidence: float = 0.95,
        risk_free_rate: float | None = None,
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

    def sharpe_confidence_interval(
        self,
        *,
        method: str = "iid_normal",
        confidence: float = 0.95,
        n_lags: int | None = None,
        risk_free: float | None = None,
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

        if isinstance(benchmark, Metrics):
            benchmark_prepared = benchmark
        elif benchmark_dates is None:
            try:
                benchmark_prepared = metrics(benchmark, kind=benchmark_kind)
            except ValueError as exc:
                if "dates are required" not in str(exc):
                    raise
                benchmark_prepared = metrics(
                    benchmark,
                    dates=self.dates,
                    kind=benchmark_kind,
                )
        else:
            benchmark_prepared = metrics(
                benchmark,
                dates=benchmark_dates,
                kind=benchmark_kind,
            )
        return BenchmarkMetrics(self, benchmark_prepared)

    def rolling_sharpe(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling Sharpe ratio."""
        from metriq.api.functions import rolling_sharpe  # noqa: PLC0415

        return rolling_sharpe(self, window, **options)

    def rolling_sortino(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling Sortino ratio."""
        from metriq.api.functions import rolling_sortino  # noqa: PLC0415

        return rolling_sortino(self, window, **options)

    def rolling_volatility(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling volatility."""
        from metriq.api.functions import rolling_volatility  # noqa: PLC0415

        return rolling_volatility(self, window, **options)

    def rolling_downside_risk(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling downside risk."""
        from metriq.api.functions import rolling_downside_risk  # noqa: PLC0415

        return rolling_downside_risk(self, window, **options)

    def rolling_max_drawdown(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling maximum drawdown."""
        from metriq.api.functions import rolling_max_drawdown  # noqa: PLC0415

        return rolling_max_drawdown(self, window, **options)

    def rolling_cagr(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling compound annual growth rate."""
        from metriq.api.functions import rolling_cagr  # noqa: PLC0415

        return rolling_cagr(self, window, **options)

    def deflated_sharpe_ratio(self, trial_sharpe_ratios: object, **options: Any) -> float:
        """Return the deflated Sharpe ratio after a selection search."""
        from metriq.api.functions import deflated_sharpe_ratio  # noqa: PLC0415

        return deflated_sharpe_ratio(self, trial_sharpe_ratios, **options)

    @staticmethod
    def expected_max_sharpe_ratio(
        n_trials: float,
        trial_sharpe_ratio_std: float,
        trial_sharpe_ratio_mean: float = 0.0,
    ) -> float:
        """Return the expected maximum Sharpe ratio across independent trials."""
        from metriq.api.functions import expected_max_sharpe_ratio  # noqa: PLC0415

        return expected_max_sharpe_ratio(
            n_trials,
            trial_sharpe_ratio_std,
            trial_sharpe_ratio_mean,
        )

    def sharpe_difference_test(self, other: object, **options: Any) -> SharpeDifferenceTest:
        """Return the paired Sharpe-difference test against another sample."""
        from metriq.api.functions import sharpe_difference_test  # noqa: PLC0415

        return sharpe_difference_test(self, other, **options)

    def _metric_values(self) -> dict[str, float]:
        """Return the scalar metric values memoized on this series."""
        return cast("dict[str, float]", self._cache.setdefault("metrics", {}))


class MetricsResult:
    """Lazy or eager view of the zero-argument scalar metrics."""

    def __init__(self, metrics: Metrics, *, eager: bool = False) -> None:
        """Bind the result to a series, optionally computing every metric."""
        self._metrics = metrics
        self._values = metrics._metric_values()  # noqa: SLF001
        if eager:
            self.to_dict()

    def __getattr__(self, name: str) -> float:
        """Compute and cache one metric on first access."""
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in METRIC_FUNCTIONS:
            msg = f"unknown metric {name!r}"
            raise AttributeError(msg)
        if name not in self._values:
            self._values[name] = float(METRIC_FUNCTIONS[name](self._metrics))
        return self._values[name]

    def __dir__(self) -> list[str]:
        """Include metric names in interactive completion."""
        return sorted({*object.__dir__(self), *METRIC_NAMES})

    def to_dict(self) -> dict[str, float]:
        """Return every zero-argument metric as a mapping."""
        values = self._values
        for name in METRIC_NAMES:
            if name not in values:
                values[name] = float(METRIC_FUNCTIONS[name](self._metrics))
        return {name: values[name] for name in METRIC_NAMES}


def _pandas_module() -> ModuleType | None:
    """Return pandas when the caller already imported it, without importing it."""
    if "pandas" not in sys.modules:
        return None
    import pandas as pd  # noqa: PLC0415

    return pd


def _from_pandas_series(
    data: Any,
    dates: object | None,
    name: str | None,
    pd: ModuleType,
) -> tuple[FloatArray, DateArray, str | None]:
    """Convert a pandas Series with a timezone-naive DatetimeIndex."""
    if dates is not None:
        msg = "dates must not be supplied together with a pandas Series"
        raise ValueError(msg)
    index = data.index
    if not isinstance(index, pd.DatetimeIndex):
        msg = f"pandas input must have a DatetimeIndex, got {type(index).__name__}"
        raise TypeError(msg)
    if index.tz is not None:
        msg = f"pandas input must have a timezone-naive DatetimeIndex, got {index.tz}"
        raise ValueError(msg)
    # Check before conversion: to_numpy(dtype=float64) would otherwise
    # silently coerce bool/string/datetime/timedelta/complex series.
    # Nullable Int64/Float64 report kinds "i"/"f" and stay accepted.
    dtype = data.dtype
    if dtype.kind not in "iuf":
        msg = f"data must be integer or floating dtype, got {dtype}"
        raise TypeError(msg)
    values = as_float64_1d(
        data.to_numpy(dtype=np.float64, na_value=np.nan),
        name="data",
    )
    dates_array = as_datetime64_ns(index.to_numpy(dtype="datetime64[ns]"), n_obs=values.size)
    series_name = data.name if isinstance(data.name, str) else None
    return values, dates_array, series_name if name is None else name


def _coerce_input(
    data: object,
    dates: object | None,
    name: str | None,
) -> tuple[FloatArray, DateArray, str | None]:
    """Normalize numpy or pandas input into values, dates, and an inferred name."""
    pd = _pandas_module()
    if pd is not None and isinstance(data, pd.Series):
        return _from_pandas_series(data, dates, name, pd)
    if pd is not None and isinstance(data, pd.DataFrame):
        msg = "pandas DataFrame input is not supported; pass one column Series at a time"
        raise TypeError(msg)
    values = as_float64_1d(data, name="data")
    if dates is None:
        msg = "dates are required for numpy input"
        raise ValueError(msg)
    if pd is not None and isinstance(dates, pd.DatetimeIndex) and dates.tz is not None:
        msg = f"dates must be timezone-naive, got {dates.tz}"
        raise ValueError(msg)
    dates_array = as_datetime64_ns(dates, n_obs=values.size)
    return values, dates_array, name


def metrics(
    data: object,
    *,
    dates: object | None = None,
    kind: str = "auto",
    annualization: float = _DEFAULT_ANNUALIZATION,
    rf: float | object = 0.0,
    name: str | None = None,
) -> Metrics:
    """Validate a price or return series and return its metric object.

    This is the only public construction path.  Numpy 1D input requires
    explicit ``dates``; a pandas ``Series`` must carry a timezone-naive
    ``DatetimeIndex``.
    """
    values, dates_array, inferred_name = _coerce_input(data, dates, name)
    resolved = detect_kind(values) if kind == "auto" else as_kind(kind)
    return Metrics._create(  # noqa: SLF001
        values,
        dates_array,
        resolved,
        annualization=annualization,
        rf=rf,
        name=inferred_name,
    )


def _metric_cache(name: str) -> Callable[[Callable[..., float]], Callable[..., float]]:
    """Cache a zero-argument metric method on its series."""

    def decorate(method: Callable[..., float]) -> Callable[..., float]:
        @functools.wraps(method)
        def wrapper(self: Metrics, *args: object, **kwargs: object) -> float:
            if args or kwargs:
                return method(self, *args, **kwargs)
            cache = self._metric_values()
            if name not in cache:
                cache[name] = method(self)
            return cache[name]

        return wrapper

    return decorate


for _name in METRIC_NAMES:
    setattr(Metrics, _name, _metric_cache(_name)(getattr(Metrics, _name)))
