"""Benchmark-relative performance metrics.

The helpers accept plain numpy arrays, align paired samples by dropping any
observation that is missing on either side, and return ``nan`` when a sample
is too short to define the statistic.  Inputs of different lengths raise
``ValueError`` rather than being silently truncated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from metriq.core.metrics import cagr, mean_return
from metriq.core.types import BoolArray, FloatArray, as_float64_1d

type AlphaBasis = Literal["geometric", "arithmetic"]
type ExcessBasis = Literal["geometric", "arithmetic"]
type MsquaredReturnBasis = Literal["cagr", "mean"]

_DEFAULT_ANNUALIZATION = 252.0
_MIN_OBSERVATIONS = 2
_MIN_FRAGILITY_OBSERVATIONS = 3
_MIN_REGRESSION_OBSERVATIONS = 3
_ALPHA_BASES = frozenset({"geometric", "arithmetic"})


def _as_values(values: object) -> FloatArray:
    """Validate a possibly empty, possibly all-missing sample."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def _check_annualization(annualization: float) -> None:
    """Validate a positive finite annualization factor."""
    if not np.isfinite(annualization) or annualization <= 0:
        msg = f"annualization must be finite and positive, got {annualization}"
        raise ValueError(msg)


def _as_alpha_basis(basis: str) -> AlphaBasis:
    """Validate an alpha compounding convention."""
    if basis not in _ALPHA_BASES:
        msg = f"alpha_basis must be 'geometric' or 'arithmetic', got {basis!r}"
        raise ValueError(msg)
    return "geometric" if basis == "geometric" else "arithmetic"


def _paired_samples(returns: object, benchmark: object) -> tuple[FloatArray, FloatArray]:
    """Return the joint non-missing samples of two aligned series."""
    left = _as_values(returns)
    right = _as_values(benchmark)
    if left.size != right.size:
        msg = f"returns length {left.size} does not match benchmark length {right.size}"
        raise ValueError(msg)
    observed = ~np.isnan(left) & ~np.isnan(right)
    return left[observed], right[observed]


def _mean_positive(values: FloatArray) -> float:
    """Return the share of strictly positive values, or NaN when empty."""
    if values.size == 0:
        return float("nan")
    return float(np.mean(values > 0))


def downside_risk(
    returns: object,
    required_return: float = 0.0,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
) -> float:
    """Calculate the downside deviation below a required return.

    All observations take part in the mean; only shortfalls below
    ``required_return`` contribute squared deviation.  Missing values are
    ignored.

    Args:
        returns: Per-period simple returns.
        required_return: Scalar minimum acceptable return per period.
        annualization: Periods per year used to annualize the deviation.
        annualize: Multiply by ``sqrt(annualization)`` when true.

    Returns:
        The downside deviation, or NaN when there are no observations.
    """
    array = _as_values(returns)
    observed = array[~np.isnan(array)]
    if observed.size == 0:
        return float("nan")
    shortfall = np.minimum(observed - required_return, 0.0)
    deviation = float(np.sqrt(np.mean(np.square(shortfall))))
    if not annualize:
        return deviation
    _check_annualization(annualization)
    return deviation * float(np.sqrt(annualization))


def stability_of_timeseries(returns: object) -> float:
    """Calculate the R-squared of a linear fit to cumulative log returns.

    Missing values are dropped before the ordinary least squares fit against
    ``arange(n)``.

    Args:
        returns: Per-period simple returns.

    Returns:
        The coefficient of determination, or NaN with fewer than two
        observations or a constant cumulative series.
    """
    array = _as_values(returns)
    observed = array[~np.isnan(array)]
    size = observed.size
    if size < _MIN_OBSERVATIONS:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        cumulative = np.cumsum(np.log1p(observed))
    if not np.all(np.isfinite(cumulative)):
        return float("nan")
    x = np.arange(size, dtype=np.float64)
    x_centered = x - x.mean()
    y_centered = cumulative - cumulative.mean()
    sum_xx = float(np.dot(x_centered, x_centered))
    sum_yy = float(np.dot(y_centered, y_centered))
    sum_xy = float(np.dot(x_centered, y_centered))
    if sum_yy == 0.0 or sum_xx == 0.0:
        return float("nan")
    return float(sum_xy * sum_xy / (sum_xx * sum_yy))


def capture(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the annualized capture ratio against a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year used to annualize both series.

    Returns:
        The annualized compounded return of ``returns`` divided by that of
        ``benchmark`` over paired observations, or NaN when undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    numerator = cagr(
        left,
        kind="returns",
        basis="periods",
        annualization=annualization,
    )
    denominator = cagr(
        right,
        kind="returns",
        basis="periods",
        annualization=annualization,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.divide(numerator, denominator))


def _subset_capture(
    left: FloatArray,
    right: FloatArray,
    mask: BoolArray,
    annualization: float,
) -> float:
    """Calculate a capture ratio over a benchmark-conditioned subset."""
    return capture(
        left[mask],
        right[mask],
        annualization=annualization,
    )


def up_capture(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the capture ratio when the benchmark is non-negative.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year used to annualize both series.

    Returns:
        The up-market capture ratio, or NaN when the subset is empty.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    return _subset_capture(left, right, right >= 0.0, annualization)


def down_capture(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the capture ratio when the benchmark is negative.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year used to annualize both series.

    Returns:
        The down-market capture ratio, or NaN when the subset is empty.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    return _subset_capture(left, right, right < 0.0, annualization)


def up_down_capture(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the ratio of up-market to down-market capture.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year used to annualize both series.

    Returns:
        The up/down capture ratio, or NaN when either leg is undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    up = up_capture(returns, benchmark, annualization=annualization)
    down = down_capture(returns, benchmark, annualization=annualization)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.divide(up, down))


@dataclass(frozen=True, slots=True)
class BattingAverage:
    """Overall, up-market, and down-market batting averages."""

    overall: float
    up_market: float
    down_market: float


def batting_average(returns: object, benchmark: object) -> BattingAverage:
    """Calculate the share of periods with positive active return.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        Overall, up-market (``benchmark >= 0``), and down-market
        (``benchmark < 0``) batting averages; an empty subset yields NaN.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    active = left - right
    return BattingAverage(
        overall=_mean_positive(active),
        up_market=_mean_positive(active[right >= 0.0]),
        down_market=_mean_positive(active[right < 0.0]),
    )


def excess_sharpe(returns: object, benchmark: object) -> float:
    """Calculate the per-period active return over its sample deviation.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        The excess Sharpe ratio without annualization, or NaN with fewer
        than two paired observations or zero active dispersion.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    active = left - right
    if active.size < _MIN_OBSERVATIONS:
        return float("nan")
    dispersion = float(active.std(ddof=1))
    if np.all(active == active[0]) or dispersion == 0.0 or not np.isfinite(dispersion):
        return float("nan")
    return float(active.mean()) / dispersion


def _as_excess_basis(basis: str) -> ExcessBasis:
    """Validate an excess-return basis."""
    if basis not in _ALPHA_BASES:
        msg = f"basis must be 'geometric' or 'arithmetic', got {basis!r}"
        raise ValueError(msg)
    return "geometric" if basis == "geometric" else "arithmetic"


def _as_msquared_return_basis(basis: str) -> MsquaredReturnBasis:
    """Validate an M-squared return basis."""
    if basis not in {"cagr", "mean"}:
        msg = f"return_basis must be 'cagr' or 'mean', got {basis!r}"
        raise ValueError(msg)
    return "cagr" if basis == "cagr" else "mean"


def tracking_error(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    annualize: bool = True,
) -> float:
    """Calculate the tracking error of active returns.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year used to annualize the deviation.
        annualize: Multiply by ``sqrt(annualization)`` when true.

    Returns:
        The sample deviation of active returns, annualized by default, or NaN
        with fewer than two paired observations.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    if left.size < _MIN_OBSERVATIONS:
        return float("nan")
    deviation = float(np.std(left - right, ddof=1))
    if not annualize:
        return deviation
    _check_annualization(annualization)
    return deviation * float(np.sqrt(annualization))


def _annualized_return(
    values: FloatArray,
    *,
    return_basis: MsquaredReturnBasis,
    annualization: float,
) -> float:
    """Return a CAGR or annualized arithmetic mean."""
    if return_basis == "cagr":
        return cagr(
            values,
            kind="returns",
            basis="periods",
            annualization=annualization,
        )
    return mean_return(values, annualization=annualization)


def active_premium(
    returns: object,
    benchmark: object,
    *,
    annualization: float = _DEFAULT_ANNUALIZATION,
    basis: str = "geometric",
) -> float:
    """Calculate the annualized active premium.

    The geometric basis is ``(1 + CAGR_strategy) / (1 + CAGR_benchmark) - 1``;
    the arithmetic basis is ``CAGR_strategy - CAGR_benchmark``.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        annualization: Periods per year used for both CAGRs.
        basis: ``"geometric"`` or ``"arithmetic"``.

    Returns:
        The active premium, or NaN when either CAGR is undefined.

    Raises:
        ValueError: If the inputs have different lengths or the basis is
            unsupported.
    """
    _check_annualization(annualization)
    excess_basis = _as_excess_basis(basis)
    left, right = _paired_samples(returns, benchmark)
    strategy = cagr(left, kind="returns", basis="periods", annualization=annualization)
    reference = cagr(right, kind="returns", basis="periods", annualization=annualization)
    if np.isnan(strategy) or np.isnan(reference):
        return float("nan")
    if excess_basis == "arithmetic":
        return strategy - reference
    denominator = 1.0 + reference
    if denominator == 0.0:
        return float("nan")
    return (1.0 + strategy) / denominator - 1.0


def _downside_deviation(
    values: FloatArray,
    *,
    annualization: float,
    annualize: bool,
) -> float:
    """Return the population downside deviation of a return sample."""
    shortfall = np.minimum(values, 0.0)
    deviation = float(np.sqrt(np.mean(np.square(shortfall))))
    return deviation * float(np.sqrt(annualization)) if annualize else deviation


def _msquared_standard(
    left: FloatArray,
    right: FloatArray,
    *,
    rf: float,
    annualization: float,
    return_basis: MsquaredReturnBasis,
) -> tuple[float, float]:
    """Return standard M-squared and the benchmark return."""
    strategy_return = _annualized_return(
        left,
        return_basis=return_basis,
        annualization=annualization,
    )
    reference_return = _annualized_return(
        right,
        return_basis=return_basis,
        annualization=annualization,
    )
    if np.isnan(strategy_return) or np.isnan(reference_return):
        return float("nan"), reference_return
    strategy_risk = float(np.std(left, ddof=0)) * float(np.sqrt(annualization))
    reference_risk = float(np.std(right, ddof=0)) * float(np.sqrt(annualization))
    if strategy_risk == 0.0 or np.isnan(strategy_risk) or np.isnan(reference_risk):
        return float("nan"), reference_return
    measure = rf + (strategy_return - rf) * reference_risk / strategy_risk
    return measure, reference_return


def _msquared_sortino(
    left: FloatArray,
    right: FloatArray,
    *,
    rf: float,
    annualization: float,
    return_basis: MsquaredReturnBasis,
) -> tuple[float, float]:
    """Return Sortino M-squared and the benchmark return."""
    strategy_return = _annualized_return(
        left,
        return_basis=return_basis,
        annualization=annualization,
    )
    reference_return = _annualized_return(
        right,
        return_basis=return_basis,
        annualization=annualization,
    )
    if np.isnan(strategy_return) or np.isnan(reference_return):
        return float("nan"), reference_return
    mar = (1.0 + rf) ** (1.0 / annualization) - 1.0
    strategy_excess = left - mar
    reference_excess = right - mar
    strategy_risk = _downside_deviation(
        strategy_excess, annualization=annualization, annualize=True
    )
    reference_risk = _downside_deviation(
        reference_excess, annualization=annualization, annualize=True
    )
    per_period_risk = _downside_deviation(
        strategy_excess, annualization=annualization, annualize=False
    )
    if (
        strategy_risk == 0.0
        or per_period_risk == 0.0
        or np.isnan(strategy_risk)
        or np.isnan(reference_risk)
    ):
        return float("nan"), reference_return
    ratio = float(np.mean(strategy_excess)) / per_period_risk
    return strategy_return + ratio * (reference_risk - strategy_risk), reference_return


def _msquared_excess(
    measure: float,
    reference_return: float,
    *,
    basis: ExcessBasis,
) -> float:
    """Apply the arithmetic or geometric excess transformation."""
    if basis == "arithmetic":
        return measure - reference_return
    denominator = 1.0 + reference_return
    if denominator == 0.0:
        return float("nan")
    return (1.0 + measure) / denominator - 1.0


def m_squared(
    returns: object,
    benchmark: object,
    *,
    rf: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    excess: bool = False,
    basis: str = "geometric",
    sortino: bool = False,
    return_basis: str = "cagr",
) -> float:
    """Calculate the Modigliani-Modigliani M-squared measure.

    Standard M-squared rescales the strategy return to the benchmark's total
    volatility.  The Sortino variant uses downside deviation for both series.
    The return basis is either the CAGR or the annualized arithmetic mean.  An
    excess result subtracts the benchmark's matched annualized return.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        rf: Annualized scalar risk-free rate.
        annualization: Periods per year.
        excess: Return the M-squared excess instead of M-squared.
        basis: ``"geometric"`` or ``"arithmetic"`` excess basis.
        sortino: Use downside deviation instead of total volatility.
        return_basis: ``"cagr"`` or ``"mean"``.

    Returns:
        The M-squared measure, or NaN when it is undefined.

    Raises:
        ValueError: If an option is invalid.
    """
    _check_annualization(annualization)
    if not np.isfinite(rf):
        msg = f"rf must be finite, got {rf}"
        raise ValueError(msg)
    excess_basis = _as_excess_basis(basis)
    selected_basis = _as_msquared_return_basis(return_basis)
    left, right = _paired_samples(returns, benchmark)
    if left.size < _MIN_OBSERVATIONS:
        return float("nan")
    if sortino:
        measure, reference_return = _msquared_sortino(
            left,
            right,
            rf=rf,
            annualization=annualization,
            return_basis=selected_basis,
        )
    else:
        measure, reference_return = _msquared_standard(
            left,
            right,
            rf=rf,
            annualization=annualization,
            return_basis=selected_basis,
        )
    if np.isnan(measure):
        return float("nan")
    if not excess:
        return measure
    return _msquared_excess(measure, reference_return, basis=excess_basis)


def _alpha_beta_pair(
    returns: FloatArray,
    benchmark: FloatArray,
    *,
    risk_free: float,
    annualization: float,
    ddof: int,
    alpha_basis: AlphaBasis,
) -> tuple[float, float]:
    """Calculate alpha and beta from already paired samples."""
    size = returns.size
    if size < _MIN_OBSERVATIONS:
        return float("nan"), float("nan")
    denominator = size - ddof
    if denominator <= 0:
        return float("nan"), float("nan")
    adjusted_returns = returns - risk_free
    adjusted_benchmark = benchmark - risk_free
    benchmark_centered = adjusted_benchmark - adjusted_benchmark.mean()
    returns_centered = adjusted_returns - adjusted_returns.mean()
    variance = float(np.dot(benchmark_centered, benchmark_centered) / denominator)
    if variance == 0.0 or not np.isfinite(variance):
        return float("nan"), float("nan")
    covariance = float(np.dot(benchmark_centered, returns_centered) / denominator)
    beta = covariance / variance
    if not np.isfinite(beta):
        return float("nan"), float("nan")
    if alpha_basis == "geometric":
        base = 1.0 + float(np.mean(adjusted_returns - beta * adjusted_benchmark))
        with np.errstate(invalid="ignore", divide="ignore"):
            alpha = float(np.power(base, annualization) - 1.0)
    else:
        alpha = (
            float(adjusted_returns.mean()) - beta * float(adjusted_benchmark.mean())
        ) * annualization
    if not np.isfinite(alpha):
        return float("nan"), beta
    return alpha, beta


def alpha_beta(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 0,
    alpha_basis: str = "geometric",
) -> tuple[float, float]:
    """Calculate annualized alpha and beta against a benchmark.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` compounds the mean active return,
            ``"arithmetic"`` annualizes the mean excess return.

    Returns:
        ``(alpha, beta)``; NaN when the sample is too short or beta is
        undefined.

    Raises:
        ValueError: If the inputs have different lengths, the annualization
            factor is not positive, or the alpha basis is unsupported.
    """
    _check_annualization(annualization)
    basis = _as_alpha_basis(alpha_basis)
    left, right = _paired_samples(returns, benchmark)
    return _alpha_beta_pair(
        left,
        right,
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=basis,
    )


def up_alpha_beta(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 0,
    alpha_basis: str = "geometric",
) -> tuple[float, float]:
    """Calculate alpha and beta when the benchmark is non-negative.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` or ``"arithmetic"`` compounding.

    Returns:
        ``(alpha, beta)`` over the up-market subset, or NaNs when undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    selected = right >= 0.0
    return alpha_beta(
        left[selected],
        right[selected],
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )


def down_alpha_beta(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 0,
    alpha_basis: str = "geometric",
) -> tuple[float, float]:
    """Calculate alpha and beta when the benchmark is negative.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` or ``"arithmetic"`` compounding.

    Returns:
        ``(alpha, beta)`` over the down-market subset, or NaNs when undefined.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    selected = right < 0.0
    return alpha_beta(
        left[selected],
        right[selected],
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )


def beta_fragility_heuristic(returns: object, benchmark: object) -> float:
    """Estimate fragility to a drop in beta.

    The heuristic uses a sorted-pair median-of-three convex combination:
    the first, middle, and last pairs by benchmark return are combined into a
    point on the benchmark range, and the strategy's return at that point is
    compared with the middle return.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.

    Returns:
        The heuristic value, or NaN with fewer than three paired observations.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    left, right = _paired_samples(returns, benchmark)
    if left.size < _MIN_FRAGILITY_OBSERVATIONS:
        return float("nan")
    order = np.argsort(right, kind="stable")
    sorted_returns = left[order]
    sorted_benchmark = right[order]
    start = 0
    mid = left.size // 2
    end = left.size - 1
    start_benchmark = sorted_benchmark[start]
    mid_benchmark = sorted_benchmark[mid]
    end_benchmark = sorted_benchmark[end]
    benchmark_range = end_benchmark - start_benchmark
    start_weight = 0.5
    end_weight = 0.5
    if benchmark_range != 0.0:
        start_weight = (end_benchmark - mid_benchmark) / benchmark_range
        end_weight = (mid_benchmark - start_benchmark) / benchmark_range
    return float(
        start_weight * sorted_returns[start]
        + end_weight * sorted_returns[end]
        - sorted_returns[mid]
    )


@dataclass(frozen=True, slots=True)
class RiskDecomposition:
    """Systematic, specific (residual), and total annualized risk."""

    systematic_risk: float
    specific_risk: float
    total_risk: float


def _risk_decomposition_pair(
    returns: FloatArray,
    benchmark: FloatArray,
    *,
    risk_free: float,
    annualization: float,
) -> RiskDecomposition:
    """Calculate the risk decomposition from already paired samples."""
    missing = RiskDecomposition(float("nan"), float("nan"), float("nan"))
    if returns.size < _MIN_REGRESSION_OBSERVATIONS:
        return missing
    excess_returns = returns - risk_free
    excess_benchmark = benchmark - risk_free
    benchmark_variance = float(np.var(excess_benchmark, ddof=1))
    if not benchmark_variance > 0.0:
        return missing
    benchmark_centered = excess_benchmark - float(excess_benchmark.mean())
    returns_centered = excess_returns - float(excess_returns.mean())
    covariance = float(np.dot(benchmark_centered, returns_centered) / (returns.size - 1))
    beta = covariance / benchmark_variance
    if not np.isfinite(beta):
        return missing
    residuals = excess_returns - beta * excess_benchmark
    scale = float(np.sqrt(annualization))
    systematic = beta * float(np.sqrt(benchmark_variance)) * scale
    specific = float(np.std(residuals, ddof=1)) * scale
    total = float(np.hypot(systematic, specific))
    if not (np.isfinite(systematic) and np.isfinite(specific) and np.isfinite(total)):
        return missing
    return RiskDecomposition(float(systematic), float(specific), float(total))


def risk_decomposition(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> RiskDecomposition:
    """Calculate systematic, specific, and total annualized risk.

    Systematic risk is ``beta * sd(benchmark excess returns)`` and specific
    (residual) risk is the sample standard deviation of the single-factor
    regression residuals, both scaled by ``sqrt(annualization)``; total risk
    is the root sum of squares, so ``total**2 = systematic**2 + specific**2``.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize the risks.

    Returns:
        A :class:`RiskDecomposition`; all-NaN with fewer than three paired
        observations or a benchmark without variation.

    Raises:
        ValueError: If the inputs have different lengths or the annualization
            factor is not positive.
    """
    _check_annualization(annualization)
    left, right = _paired_samples(returns, benchmark)
    return _risk_decomposition_pair(left, right, risk_free=risk_free, annualization=annualization)


def appraisal_ratio(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
) -> float:
    """Calculate the Appraisal Ratio (annualized alpha over specific risk).

    The numerator is the annualized arithmetic alpha of
    :func:`alpha_beta` with ``alpha_basis="arithmetic"``; the denominator is
    the annualized specific (residual) risk from :func:`risk_decomposition`.
    The ratio is therefore the arithmetic-alpha form annualized by
    ``sqrt(annualization)`` relative to the per-period
    ``alpha / residual sd``.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha and risk.

    Returns:
        The Appraisal Ratio, or NaN with fewer than three paired
        observations, an undefined beta, or zero specific risk.

    Raises:
        ValueError: If the inputs have different lengths or the annualization
            factor is not positive.
    """
    _check_annualization(annualization)
    left, right = _paired_samples(returns, benchmark)
    if left.size < _MIN_REGRESSION_OBSERVATIONS:
        return float("nan")
    alpha, beta = _alpha_beta_pair(
        left,
        right,
        risk_free=risk_free,
        annualization=annualization,
        ddof=1,
        alpha_basis="arithmetic",
    )
    if np.isnan(alpha) or np.isnan(beta):
        return float("nan")
    specific = _risk_decomposition_pair(
        left, right, risk_free=risk_free, annualization=annualization
    ).specific_risk
    if np.isnan(specific) or specific == 0.0:
        return float("nan")
    return float(alpha / specific)


def bull_beta(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 0,
    alpha_basis: str = "geometric",
) -> float:
    """Calculate beta over bull (non-negative benchmark) periods.

    This is the beta leg of :func:`up_alpha_beta`, under the same regime
    definition: periods whose benchmark return is non-negative.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` or ``"arithmetic"`` compounding.

    Returns:
        The bull-market beta, or NaN when undefined.
    """
    return up_alpha_beta(
        returns,
        benchmark,
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )[1]


def bear_beta(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 0,
    alpha_basis: str = "geometric",
) -> float:
    """Calculate beta over bear (negative benchmark) periods.

    This is the beta leg of :func:`down_alpha_beta`, under the same regime
    definition: periods whose benchmark return is negative.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` or ``"arithmetic"`` compounding.

    Returns:
        The bear-market beta, or NaN when undefined.
    """
    return down_alpha_beta(
        returns,
        benchmark,
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )[1]


def timing_ratio(
    returns: object,
    benchmark: object,
    *,
    risk_free: float = 0.0,
    annualization: float = _DEFAULT_ANNUALIZATION,
    ddof: int = 0,
    alpha_basis: str = "geometric",
) -> float:
    """Calculate the Timing Ratio (bull beta over bear beta).

    Above 1, the series moved more with the benchmark in non-negative
    benchmark periods than in negative ones.

    Args:
        returns: Per-period simple returns.
        benchmark: Aligned benchmark returns.
        risk_free: Per-period risk-free return subtracted from both series.
        annualization: Periods per year used to annualize alpha.
        ddof: Delta degrees of freedom for the covariance and variance.
        alpha_basis: ``"geometric"`` or ``"arithmetic"`` compounding.

    Returns:
        The Timing Ratio, or NaN when either beta is undefined or the bear
        beta is zero.
    """
    bull = bull_beta(
        returns,
        benchmark,
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )
    bear = bear_beta(
        returns,
        benchmark,
        risk_free=risk_free,
        annualization=annualization,
        ddof=ddof,
        alpha_basis=alpha_basis,
    )
    if np.isnan(bull) or np.isnan(bear) or bear == 0.0:
        return float("nan")
    return float(bull / bear)
