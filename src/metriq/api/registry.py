"""Registry of scalar metrics exposed by the official API.

The registry is the single source of truth for the lazy metrics namespace and
the per-metric test matrix.  Every entry is a unary callable that accepts a
:class:`~metriq.api.prepared.Prepared` instance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from metriq.api import functions

if TYPE_CHECKING:
    from metriq.api.prepared import Prepared

type MetricFunction = Callable[["Prepared"], float]
type ShortSampleResult = Literal["finite", "nan"]


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """One metric exposed through the lazy namespace.

    Attributes:
        name: Public metric name.
        function: Unary callable accepting a prepared series.
        short_sample: Expected result on the canonical short fixture.
    """

    name: str
    function: MetricFunction
    short_sample: ShortSampleResult = "finite"


METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("cagr", functions.cagr),
    MetricSpec("mean", functions.mean),
    MetricSpec("volatility", functions.volatility),
    MetricSpec("sharpe", functions.sharpe),
    MetricSpec("sortino", functions.sortino),
    MetricSpec("calmar", functions.calmar),
    MetricSpec("max_drawdown", functions.max_drawdown),
    MetricSpec("total_return", functions.total_return),
    MetricSpec("skew", functions.skew),
    MetricSpec("kurtosis", functions.kurtosis),
    MetricSpec("best", functions.best),
    MetricSpec("worst", functions.worst),
    MetricSpec("win_rate", functions.win_rate),
    MetricSpec("profit_factor", functions.profit_factor),
    MetricSpec("var", functions.var),
    MetricSpec("cvar", functions.cvar),
    MetricSpec("downside_risk", functions.downside_risk),
    MetricSpec("stability", functions.stability),
    MetricSpec("evar", functions.evar),
    MetricSpec("edar", functions.edar),
    MetricSpec("dar", functions.dar),
    MetricSpec("cdar", functions.cdar),
    MetricSpec("gini", functions.gini),
    MetricSpec("mad", functions.mad),
    MetricSpec("entropic_risk", functions.entropic_risk),
    MetricSpec("first_lower_partial_moment", functions.first_lower_partial_moment),
    MetricSpec("fourth_lower_partial_moment", functions.fourth_lower_partial_moment),
    MetricSpec("probabilistic_sharpe_ratio", functions.probabilistic_sharpe_ratio),
    MetricSpec("adjusted_sortino", functions.adjusted_sortino),
    MetricSpec("omega", functions.omega),
    MetricSpec("gain_to_pain_ratio", functions.gain_to_pain_ratio),
    MetricSpec("avg_up_return", functions.avg_up_return),
    MetricSpec("avg_down_return", functions.avg_down_return),
    MetricSpec("avg_win_return", functions.avg_win_return),
    MetricSpec("avg_loss_return", functions.avg_loss_return),
    MetricSpec("payoff_ratio", functions.payoff_ratio),
    MetricSpec("win_loss_ratio", functions.win_loss_ratio),
    MetricSpec("tail_ratio", functions.tail_ratio),
    MetricSpec("outlier_win_ratio", functions.outlier_win_ratio),
    MetricSpec("outlier_loss_ratio", functions.outlier_loss_ratio),
    MetricSpec("common_sense_ratio", functions.common_sense_ratio),
    MetricSpec("cpc_index", functions.cpc_index),
    MetricSpec("recovery_factor", functions.recovery_factor),
    MetricSpec("ulcer_index", functions.ulcer_index),
    MetricSpec("serenity_index", functions.serenity_index),
    MetricSpec("expected_return", functions.expected_return),
    MetricSpec("profit_ratio", functions.profit_ratio),
    MetricSpec("risk_return_ratio", functions.risk_return_ratio),
    MetricSpec("ulcer_performance_index", functions.ulcer_performance_index),
    MetricSpec("risk_adjusted_return", functions.risk_adjusted_return),
    MetricSpec("kelly_criterion", functions.kelly_criterion),
    MetricSpec("risk_of_ruin", functions.risk_of_ruin),
    MetricSpec("consecutive_wins", functions.consecutive_wins),
    MetricSpec("consecutive_losses", functions.consecutive_losses),
    MetricSpec("autocorr_penalty", functions.autocorr_penalty),
    MetricSpec("window_return", functions.window_return),
    MetricSpec("window_cagr", functions.window_cagr),
    MetricSpec("anchored_cagr", functions.anchored_cagr, short_sample="nan"),
    MetricSpec("twelve_month_win_rate", functions.twelve_month_win_rate, short_sample="nan"),
    MetricSpec("positive_share", functions.positive_share),
    MetricSpec("exposure", functions.exposure),
    MetricSpec("avg_nonzero_return", functions.avg_nonzero_return),
    MetricSpec("win_year_rate", functions.win_year_rate),
)
