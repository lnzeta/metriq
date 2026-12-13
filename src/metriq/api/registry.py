"""Registry of scalar metrics exposed by the official API.

The registry is the single source of truth for the lazy metrics namespace and
the per-metric test matrix.  Every entry is a unary callable that accepts a
:class:`~metriq.api.prepared.Metrics` instance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from metriq.api import functions

if TYPE_CHECKING:
    from metriq.api.metrics import Metrics

type MetricFunction = Callable[["Metrics"], float]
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
    MetricSpec("pain_index", functions.pain_index),
    MetricSpec("pain_ratio", functions.pain_ratio),
    MetricSpec("sterling_ratio", functions.sterling_ratio),
    MetricSpec("burke_ratio", functions.burke_ratio),
    MetricSpec("kappa_ratio", functions.kappa_ratio),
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


PUBLIC_CORE_METRICS: frozenset[str] = frozenset(
    {
        "total_return",
        "cagr",
        "anchored_cagr",
        "mean_return",
        "volatility",
        "sharpe",
        "sortino",
        "calmar",
        "skew",
        "kurtosis",
        "best",
        "worst",
        "win_rate",
        "profit_factor",
        "value_at_risk",
        "conditional_value_at_risk",
        "avg_up_return",
        "avg_down_return",
        "positive_share",
        "win_year_rate",
        "twelve_month_win_rate",
        "autocorr_penalty",
        "exposure",
        "adjusted_sortino",
        "probabilistic_sharpe_ratio",
        "omega",
        "gain_to_pain_ratio",
        "avg_win_return",
        "avg_loss_return",
        "payoff_ratio",
        "win_loss_ratio",
        "tail_ratio",
        "outlier_win_ratio",
        "outlier_loss_ratio",
        "common_sense_ratio",
        "cpc_index",
        "recovery_factor",
        "ulcer_index",
        "serenity_index",
        "window_return",
        "window_cagr",
        "expected_return",
        "avg_nonzero_return",
        "profit_ratio",
        "risk_return_ratio",
        "ulcer_performance_index",
        "risk_adjusted_return",
        "kelly_criterion",
        "risk_of_ruin",
        "correlation",
        "r_squared",
        "beta",
        "alpha",
        "information_ratio",
        "treynor_ratio",
        "consecutive_wins",
        "consecutive_losses",
        "downside_risk",
        "stability_of_timeseries",
        "capture",
        "up_capture",
        "down_capture",
        "up_down_capture",
        "batting_average",
        "active_premium",
        "m_squared",
        "tracking_error",
        "minimum_track_record_length",
        "alpha_beta",
        "up_alpha_beta",
        "down_alpha_beta",
        "beta_fragility_heuristic",
        "drawdown_result",
        "drawdown_summary",
        "max_drawdown",
        "avg_drawdown",
        "avg_drawdown_days",
        "rolling_volatility",
        "rolling_sharpe",
        "rolling_sortino",
        "rolling_downside_risk",
        "rolling_excess_sharpe",
        "rolling_beta",
        "rolling_alpha",
        "rolling_alpha_beta",
        "rolling_capture",
        "rolling_up_capture",
        "rolling_down_capture",
        "rolling_up_down_capture",
        "rolling_max_drawdown",
        "rolling_cagr",
        "rolling_correlation",
        "sharpe_confidence_interval",
        "sharpe_difference_test",
        "expected_max_sharpe_ratio",
        "deflated_sharpe_ratio",
        "pain_index",
        "pain_ratio",
        "sterling_ratio",
        "burke_ratio",
        "kappa_ratio",
        "appraisal_ratio",
        "risk_decomposition",
        "bull_beta",
        "bear_beta",
        "timing_ratio",
        "mean_absolute_deviation",
        "first_lower_partial_moment",
        "fourth_lower_partial_moment",
        "entropic_risk_measure",
        "gini_mean_difference",
        "evar",
        "edar",
        "dar",
        "cdar",
        "batch_metrics",
    }
)

ADAPTER_ONLY_CORE_METRICS: dict[str, str] = {
    "cagr_from_total": "used by compatibility adapters for annualization",
    "excess_sharpe": "replaced by information_ratio in the official API",
    "drawdown_series": "drawdown plumbing used by adapters and API internals",
    "drawdown_episodes": "drawdown plumbing used by adapters and API internals",
    "auto_drawdown_series": "returns-or-prices drawdown detection for adapters",
    "auto_max_drawdown": "returns-or-prices drawdown detection for adapters",
    "gpd_risk_estimates": "exposed through the empyrical adapter only",
    "gpd_risk_estimates_aligned": "exposed through the empyrical adapter only",
    "montecarlo_paths": "exposed through the quantstats adapter only",
    "terminal_stats": "exposed through the quantstats adapter only",
    "max_drawdown_stats": "exposed through the quantstats adapter only",
    "bust_probability": "exposed through the quantstats adapter only",
    "goal_probability": "exposed through the quantstats adapter only",
    "montecarlo_sharpe": "exposed through the quantstats adapter only",
    "montecarlo_drawdown": "exposed through the quantstats adapter only",
    "montecarlo_cagr": "exposed through the quantstats adapter only",
    "monthly_returns_table": "exposed through the quantstats adapter only",
    "distribution_summary": "exposed through the quantstats adapter only",
    "compare_table": "exposed through the quantstats adapter only",
}

INTERNAL_CORE_METRICS: dict[str, str] = {
    "annualized_total": "scalar annualization helper",
    "max_drawdown_rows": "row-wise drawdown helper for the batch kernel",
    "validate_sample_weight": "sample-weight validation helper for the risk primitives",
}
