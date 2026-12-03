"""A reusable benchmark-relative metric view for a prepared strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from metriq.core import benchmark as core_benchmark
from metriq.core import metrics as core_metrics
from metriq.core import periods as core_periods

if TYPE_CHECKING:
    from metriq.api.prepared import Prepared
    from metriq.core.benchmark import BattingAverage
    from metriq.core.types import FloatArray


def _scalar_rf(prepared: Prepared) -> float:
    """Return the prepared scalar risk-free rate."""
    array = np.asarray(prepared.rf, dtype=np.float64)
    if array.ndim != 0:
        msg = "benchmark alpha requires a scalar risk-free rate"
        raise TypeError(msg)
    return float(array.item())


@dataclass(frozen=True, slots=True, eq=False)
class BenchmarkMetrics:
    """Benchmark-relative metrics aligned once on common dates.

    Attributes:
        prepared: The strategy series.
        benchmark: The benchmark series.
    """

    prepared: Prepared
    benchmark: Prepared
    _values: FloatArray = field(init=False, repr=False)
    _benchmark_values: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Align the strategy and benchmark on common dates once."""
        aligned = core_periods.align_benchmark_returns(
            self.prepared.returns,
            self.prepared.dates,
            self.benchmark.returns,
            self.benchmark.dates,
        )
        benchmark_values = aligned.benchmark
        if benchmark_values is None:  # pragma: no cover - a benchmark is required
            msg = "benchmark alignment produced no benchmark"
            raise ValueError(msg)
        object.__setattr__(self, "_values", aligned.values)
        object.__setattr__(self, "_benchmark_values", benchmark_values)

    @property
    def alpha_beta(self) -> tuple[float, float]:
        """Return annualized alpha and beta."""
        return core_benchmark.alpha_beta(
            self._values,
            self._benchmark_values,
            risk_free=_scalar_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    @property
    def alpha(self) -> float:
        """Return annualized alpha."""
        return self.alpha_beta[0]

    @property
    def beta(self) -> float:
        """Return benchmark beta."""
        return self.alpha_beta[1]

    @property
    def correlation(self) -> float:
        """Return the Pearson correlation."""
        return core_metrics.correlation(self._values, self._benchmark_values)

    @property
    def r_squared(self) -> float:
        """Return the coefficient of determination."""
        return core_metrics.r_squared(self._values, self._benchmark_values)

    @property
    def information_ratio(self) -> float:
        """Return the per-period information ratio."""
        return core_metrics.information_ratio(self._values, self._benchmark_values)

    @property
    def annualized_information_ratio(self) -> float:
        """Return the annualized information ratio."""
        return self.information_ratio * float(np.sqrt(self.prepared.annualization))

    @property
    def tracking_error(self) -> float:
        """Return the annualized tracking error."""
        return core_benchmark.tracking_error(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    @property
    def active_premium(self) -> float:
        """Return the geometric active premium."""
        return core_benchmark.active_premium(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    @property
    def m_squared(self) -> float:
        """Return the standard CAGR-based M-squared measure."""
        return core_benchmark.m_squared(
            self._values,
            self._benchmark_values,
            rf=_scalar_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    @property
    def treynor_ratio(self) -> float:
        """Return the Treynor ratio."""
        return core_metrics.treynor_ratio(
            self._values,
            self._benchmark_values,
            _scalar_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    @property
    def up_alpha_beta(self) -> tuple[float, float]:
        """Return alpha and beta in non-negative benchmark periods."""
        return core_benchmark.up_alpha_beta(
            self._values,
            self._benchmark_values,
            risk_free=_scalar_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    @property
    def down_alpha_beta(self) -> tuple[float, float]:
        """Return alpha and beta in negative benchmark periods."""
        return core_benchmark.down_alpha_beta(
            self._values,
            self._benchmark_values,
            risk_free=_scalar_rf(self.prepared),
            annualization=self.prepared.annualization,
        )

    @property
    def beta_fragility_heuristic(self) -> float:
        """Return the beta-fragility heuristic."""
        return core_benchmark.beta_fragility_heuristic(self._values, self._benchmark_values)

    @property
    def capture(self) -> float:
        """Return the annualized capture ratio."""
        return core_benchmark.capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    @property
    def up_capture(self) -> float:
        """Return the up-market capture ratio."""
        return core_benchmark.up_capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    @property
    def down_capture(self) -> float:
        """Return the down-market capture ratio."""
        return core_benchmark.down_capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    @property
    def up_down_capture(self) -> float:
        """Return the up-market to down-market capture ratio."""
        return core_benchmark.up_down_capture(
            self._values,
            self._benchmark_values,
            annualization=self.prepared.annualization,
        )

    @property
    def batting_average(self) -> BattingAverage:
        """Return overall, up-market, and down-market batting averages."""
        return core_benchmark.batting_average(self._values, self._benchmark_values)
