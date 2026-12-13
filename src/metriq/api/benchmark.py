"""A reusable benchmark-relative metric view for a prepared strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from metriq.core import benchmark as core_benchmark
from metriq.core import metrics as core_metrics
from metriq.core import periods as core_periods
from metriq.core import returns as core_returns

if TYPE_CHECKING:
    from metriq.api.metrics import Metrics
    from metriq.core.benchmark import BattingAverage, RiskDecomposition
    from metriq.core.types import FloatArray


def _scalar_rf(prepared: Metrics) -> float:
    """Return the prepared scalar risk-free rate."""
    array = np.asarray(prepared.rf, dtype=np.float64)
    if array.ndim != 0:
        msg = "benchmark alpha requires a scalar risk-free rate"
        raise TypeError(msg)
    return float(array.item())


def _per_period_rf(prepared: Metrics) -> float:
    """Return the per-period risk-free rate for core benchmark regressions.

    ``Metrics.rf`` is an annualized scalar, while the core benchmark
    regressions subtract a per-period rate from both series.  Deannualize
    exactly as ``excess_returns`` does for Sharpe/Sortino.
    """
    scalar = _scalar_rf(prepared)
    rates = core_returns.deannualize_rates(np.array([scalar]), prepared.annualization)
    return float(rates[0])


@dataclass(frozen=True, slots=True, eq=False)
class BenchmarkMetrics:
    """Benchmark-relative metrics aligned once on common dates.

    Attributes:
        prepared: The strategy series.
        benchmark: The benchmark series.
    """

    prepared: Metrics
    benchmark: Metrics
    _values: FloatArray = field(init=False, repr=False)
    _benchmark_values: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Align the strategy and benchmark on common dates once."""
        aligned = core_periods.align_benchmark_returns(
            self.prepared.returns(),
            self.prepared.dates,
            self.benchmark.returns(),
            self.benchmark.dates,
            from_returns=True,
        )
        benchmark_values = aligned.benchmark
        if benchmark_values is None:  # pragma: no cover - a benchmark is required
            msg = "benchmark alignment produced no benchmark"
            raise ValueError(msg)
        object.__setattr__(self, "_values", aligned.values)
        object.__setattr__(self, "_benchmark_values", benchmark_values)

    def alpha_beta(self) -> tuple[float, float]:
        """Return annualized alpha and beta."""
        return core_benchmark.alpha_beta(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def alpha(self) -> float:
        """Return annualized alpha."""
        return self.alpha_beta()[0]

    def beta(self) -> float:
        """Return benchmark beta."""
        return self.alpha_beta()[1]

    def correlation(self) -> float:
        """Return the Pearson correlation."""
        return core_metrics.correlation(self._values, self._benchmark_values)

    def r_squared(self) -> float:
        """Return the coefficient of determination."""
        return core_metrics.r_squared(self._values, self._benchmark_values)

    def information_ratio(self) -> float:
        """Return the per-period information ratio."""
        return core_metrics.information_ratio(self._values, self._benchmark_values)

    def annualized_information_ratio(self) -> float:
        """Return the annualized information ratio."""
        return self.information_ratio() * float(np.sqrt(self.prepared.annualization))

    def tracking_error(self, **options: Any) -> float:
        """Return the annualized tracking error."""
        return core_benchmark.tracking_error(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
            **options,
        )

    def active_premium(self, **options: Any) -> float:
        """Return the geometric active premium."""
        return core_benchmark.active_premium(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
            **options,
        )

    def m_squared(self, **options: Any) -> float:
        """Return the standard CAGR-based M-squared measure."""
        rf = options.pop("rf", None)
        return core_benchmark.m_squared(
            self._values,
            self._benchmark_values,
            rf=_scalar_rf(self.prepared) if rf is None else rf,
            annualization=self.prepared.annualization,
            **options,
        )

    def treynor_ratio(self) -> float:
        """Return the Treynor ratio."""
        return core_metrics.treynor_ratio(
            self._values,
            self._benchmark_values,
            _scalar_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def up_alpha_beta(self) -> tuple[float, float]:
        """Return alpha and beta in non-negative benchmark periods."""
        return core_benchmark.up_alpha_beta(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def down_alpha_beta(self) -> tuple[float, float]:
        """Return alpha and beta in negative benchmark periods."""
        return core_benchmark.down_alpha_beta(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def beta_fragility_heuristic(self) -> float:
        """Return the beta-fragility heuristic."""
        return core_benchmark.beta_fragility_heuristic(self._values, self._benchmark_values)

    def appraisal_ratio(self) -> float:
        """Return the Appraisal Ratio (annualized arithmetic alpha over specific risk)."""
        return core_benchmark.appraisal_ratio(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def risk_decomposition(self) -> RiskDecomposition:
        """Return systematic, specific, and total annualized risk."""
        return core_benchmark.risk_decomposition(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def systematic_risk(self) -> float:
        """Return the annualized systematic risk."""
        return self.risk_decomposition().systematic_risk

    def specific_risk(self) -> float:
        """Return the annualized specific (residual) risk."""
        return self.risk_decomposition().specific_risk

    def total_risk(self) -> float:
        """Return the annualized total risk."""
        return self.risk_decomposition().total_risk

    def bull_beta(self) -> float:
        """Return beta in non-negative benchmark periods."""
        return core_benchmark.bull_beta(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def bear_beta(self) -> float:
        """Return beta in negative benchmark periods."""
        return core_benchmark.bear_beta(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def timing_ratio(self) -> float:
        """Return the bull-to-bear beta Timing Ratio."""
        return core_benchmark.timing_ratio(
            self._values,
            self._benchmark_values,
            risk_free=_per_period_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    def capture(self, **options: Any) -> float:
        """Return the annualized capture ratio."""
        return core_benchmark.capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
            **options,
        )

    def up_capture(self) -> float:
        """Return the up-market capture ratio."""
        return core_benchmark.up_capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    def down_capture(self) -> float:
        """Return the down-market capture ratio."""
        return core_benchmark.down_capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    def up_down_capture(self) -> float:
        """Return the up-market to down-market capture ratio."""
        return core_benchmark.up_down_capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    def batting_average(self) -> BattingAverage:
        """Return overall, up-market, and down-market batting averages."""
        return core_benchmark.batting_average(self._values, self._benchmark_values)

    def rolling_alpha(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling benchmark alpha."""
        from metriq.api.functions import rolling_alpha  # noqa: PLC0415

        return rolling_alpha(self.prepared, self.benchmark, window, **options)

    def rolling_beta(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling benchmark beta."""
        from metriq.api.functions import rolling_beta  # noqa: PLC0415

        return rolling_beta(self.prepared, self.benchmark, window, **options)

    def rolling_alpha_beta(self, window: int, **options: Any) -> tuple[FloatArray, FloatArray]:
        """Return rolling alpha and beta."""
        from metriq.api.functions import rolling_alpha_beta  # noqa: PLC0415

        return rolling_alpha_beta(self.prepared, self.benchmark, window, **options)

    def rolling_capture(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling capture ratio."""
        from metriq.api.functions import rolling_capture  # noqa: PLC0415

        return rolling_capture(self.prepared, self.benchmark, window, **options)

    def rolling_correlation(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling correlation with the benchmark."""
        from metriq.api.functions import rolling_correlation  # noqa: PLC0415

        return rolling_correlation(self.prepared, self.benchmark, window, **options)

    def rolling_up_capture(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling up-market capture ratio."""
        from metriq.api.functions import rolling_up_capture  # noqa: PLC0415

        return rolling_up_capture(self.prepared, self.benchmark, window, **options)

    def rolling_down_capture(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling down-market capture ratio."""
        from metriq.api.functions import rolling_down_capture  # noqa: PLC0415

        return rolling_down_capture(self.prepared, self.benchmark, window, **options)

    def rolling_up_down_capture(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling up/down capture ratio."""
        from metriq.api.functions import rolling_up_down_capture  # noqa: PLC0415

        return rolling_up_down_capture(self.prepared, self.benchmark, window, **options)

    def rolling_excess_sharpe(self, window: int, **options: Any) -> FloatArray:
        """Return a rolling excess Sharpe ratio."""
        from metriq.api.functions import rolling_excess_sharpe  # noqa: PLC0415

        return rolling_excess_sharpe(self.prepared, self.benchmark, window, **options)
