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

from metriq.core.metrics import cagr
from metriq.core.types import BoolArray, FloatArray, as_float64_1d

type AlphaBasis = Literal["geometric", "arithmetic"]

_DEFAULT_ANNUALIZATION = 252.0
_MIN_OBSERVATIONS = 2
_MIN_FRAGILITY_OBSERVATIONS = 3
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
