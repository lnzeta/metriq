"""Monte Carlo resampling helpers for return distributions.

The helpers shuffle observed returns to build alternative return paths: the
first column is the original path and the remaining columns are independent
permutations. Cumulative *wealth* paths are stored as numpy arrays, leaving
formatting to adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from metriq.core.types import FloatArray, as_float64_1d

_DEFAULT_SIMS = 1000
_PERIODS_PER_YEAR = 252.0
_STD_MIN_OBSERVATIONS = 2
_PERCENTILES = (5.0, 25.0, 75.0, 95.0)


@dataclass(frozen=True, slots=True)
class MonteCarloPaths:
    """Shuffled cumulative wealth paths from a Monte Carlo resampling.

    Attributes:
        data: Cumulative wealth paths with shape ``(n_obs, sims)``.  Column
            zero is the original (unshuffled) path; the remaining columns are
            independent permutations of the input returns.
        original: The original cumulative wealth path with shape ``(n_obs,)``;
            equal to ``data[:, 0]``.
        bust_threshold: Optional drawdown threshold (a negative fraction)
            recorded for :func:`bust_probability`.
        goal_threshold: Optional cumulative return threshold recorded for
            :func:`goal_probability`.
    """

    data: FloatArray
    original: FloatArray
    bust_threshold: float | None = None
    goal_threshold: float | None = None
    _cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)


def montecarlo_paths(
    returns: object,
    *,
    sims: int = _DEFAULT_SIMS,
    seed: int | None = None,
    bust_threshold: float | None = None,
    goal_threshold: float | None = None,
) -> MonteCarloPaths:
    """Create shuffled cumulative wealth paths from simple returns.

    The first column is the original series and each of the remaining
    ``sims - 1`` columns is a fresh permutation drawn from
    ``numpy.random.default_rng(seed)``.

    Args:
        returns: 1D array-like of simple period returns.
        sims: Total number of paths, including the original path.
        seed: Seed for ``numpy.random.default_rng``.
        bust_threshold: Optional drawdown threshold recorded in the bundle.
        goal_threshold: Optional cumulative-return threshold recorded in the
            bundle.

    Returns:
        A :class:`MonteCarloPaths` bundle of cumulative growth factors.

    Raises:
        ValueError: If ``returns`` is not 1D, empty, or contains a
            non-finite value, or if ``sims`` is less than one.
        TypeError: If ``returns`` has a non-numeric dtype.
    """
    values = as_float64_1d(returns, name="returns")
    if not np.isfinite(values).all():
        msg = "returns must contain only finite values"
        raise ValueError(msg)
    if isinstance(sims, bool) or not isinstance(sims, (int, np.integer)):
        msg = f"sims must be an integer, got {sims!r}"
        raise TypeError(msg)
    sims = int(sims)
    if sims < 1:
        msg = f"sims must be at least 1, got {sims}"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    n_obs = values.size
    simulated = np.empty((n_obs, sims), dtype=np.float64)
    simulated[:, 0] = values
    for column in range(1, sims):
        simulated[:, column] = rng.permutation(values)
    simulated += 1.0
    cumulative = np.cumprod(simulated, axis=0, out=simulated)
    return MonteCarloPaths(
        data=cumulative,
        original=cumulative[:, 0].copy(),
        bust_threshold=bust_threshold,
        goal_threshold=goal_threshold,
    )


def terminal_stats(paths: MonteCarloPaths) -> dict[str, float]:
    """Summarize terminal cumulative returns across simulated paths.

    The summary reports cumulative returns (terminal wealth minus one), not
    wealth multiples.

    Args:
        paths: Simulated wealth paths.

    Returns:
        A dictionary with ``min``, ``max``, ``mean``, ``median``, ``std``,
        ``percentile_5``, ``percentile_25``, ``percentile_75``, and
        ``percentile_95``.  ``std`` uses the sample (``ddof=1``) convention.
    """
    terminal = paths.data[-1] - 1.0
    return _distribution_stats(terminal)


def max_drawdown_stats(paths: MonteCarloPaths) -> dict[str, float]:
    """Summarize maximum drawdowns across simulated paths.

    The summary reports summary statistics for the simulated drawdowns.

    Args:
        paths: Simulated wealth paths.

    Returns:
        A dictionary with ``min``, ``max``, ``mean``, ``median``, ``std``,
        ``percentile_5``, and ``percentile_95``.  ``std`` uses the sample
        (``ddof=1``) convention.
    """
    drawdowns = _path_drawdowns(paths)
    return _distribution_stats(drawdowns, percentiles=(5.0, 95.0))


def bust_probability(paths: MonteCarloPaths, threshold: float | None = None) -> float:
    """Return the share of paths whose maximum drawdown hits a threshold.

    Args:
        paths: Simulated wealth paths.
        threshold: Drawdown threshold as a negative fraction (for example
            ``-0.2``).  When omitted, ``paths.bust_threshold`` is used.

    Returns:
        A probability in ``[0, 1]``.

    Raises:
        ValueError: If no threshold is supplied or stored on ``paths``.
    """
    cutoff = paths.bust_threshold if threshold is None else threshold
    if cutoff is None:
        msg = "a bust threshold is required"
        raise ValueError(msg)
    drawdowns = _path_drawdowns(paths)
    return float(np.count_nonzero(drawdowns <= cutoff) / drawdowns.size)


def goal_probability(paths: MonteCarloPaths, threshold: float | None = None) -> float:
    """Return the share of paths whose terminal return reaches a threshold.

    Args:
        paths: Simulated wealth paths.
        threshold: Cumulative return threshold (for example ``1.0`` for a
            100% gain).  When omitted, ``paths.goal_threshold`` is used.

    Returns:
        A probability in ``[0, 1]``.

    Raises:
        ValueError: If no threshold is supplied or stored on ``paths``.
    """
    cutoff = paths.goal_threshold if threshold is None else threshold
    if cutoff is None:
        msg = "a goal threshold is required"
        raise ValueError(msg)
    terminal = paths.data[-1] - 1.0
    return float(np.count_nonzero(terminal >= cutoff) / terminal.size)


def montecarlo_sharpe(
    returns: object,
    *,
    sims: int = _DEFAULT_SIMS,
    rf: float = 0.0,
    periods: int = 252,
    seed: int | None = None,
) -> FloatArray:
    """Return the simulated distribution of annualized Sharpe ratios.

    Each cumulative path is converted back to simple returns, the first
    observation is dropped, and ``(mean - rf / periods) / std * sqrt(periods)``
    is computed with the sample standard deviation. Paths whose return standard
    deviation is zero or non-finite are omitted. The helper returns the
    simulated Sharpe values themselves.

    Args:
        returns: 1D array-like of simple period returns.
        sims: Total number of paths, including the original path.
        rf: Annual risk-free rate.
        periods: Periods per year used for annualization.
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        A 1D float array of simulated, annualized Sharpe ratios.
    """
    paths = montecarlo_paths(returns, sims=sims, seed=seed)
    growth = paths.data
    if growth.shape[0] < _STD_MIN_OBSERVATIONS:
        return np.empty(0, dtype=np.float64)
    simple = (growth[1:] - growth[:-1]) / growth[:-1]
    mean = np.mean(simple, axis=0)
    std = np.std(simple, axis=0, ddof=1)
    valid = (std > 0.0) & np.isfinite(std)
    sharpe = (mean - rf / periods) / std * np.sqrt(periods)
    return np.ascontiguousarray(sharpe[valid], dtype=np.float64)


def montecarlo_drawdown(
    returns: object,
    *,
    sims: int = _DEFAULT_SIMS,
    seed: int | None = None,
) -> FloatArray:
    """Return the simulated distribution of maximum drawdowns.

    The helper returns the per-simulation maximum drawdowns themselves.

    Args:
        returns: 1D array-like of simple period returns.
        sims: Total number of paths, including the original path.
        seed: Seed for ``numpy.random.default_rng``.
        bust_threshold: Optional drawdown threshold recorded in the bundle.
        goal_threshold: Optional cumulative-return threshold recorded in the
            bundle.

    Returns:
        A 1D float array with one maximum drawdown per simulated path.
    """
    paths = montecarlo_paths(returns, sims=sims, seed=seed)
    return _max_drawdowns(paths.data)


def montecarlo_cagr(
    returns: object,
    *,
    sims: int = _DEFAULT_SIMS,
    seed: int | None = None,
) -> FloatArray:
    """Return the simulated distribution of compound annual growth rates.

    The CAGR uses 252 periods per year and computes
    ``(1 + terminal_return) ** (1 / years) - 1``. Paths whose terminal
    cumulative return is at most ``-1`` cannot be annualized and are omitted.
    The helper returns the per-simulation CAGR values themselves.

    Args:
        returns: 1D array-like of simple period returns.
        sims: Total number of paths, including the original path.
        seed: Seed for ``numpy.random.default_rng``.
        bust_threshold: Optional drawdown threshold recorded in the bundle.
        goal_threshold: Optional cumulative-return threshold recorded in the
            bundle.

    Returns:
        A 1D float array of simulated CAGR values.
    """
    paths = montecarlo_paths(returns, sims=sims, seed=seed)
    years = paths.data.shape[0] / _PERIODS_PER_YEAR
    terminal = paths.data[-1] - 1.0
    valid = terminal > -1.0
    growth = 1.0 + terminal[valid]
    return np.ascontiguousarray((growth ** (1.0 / years)) - 1.0, dtype=np.float64)


def _path_drawdowns(paths: MonteCarloPaths) -> FloatArray:
    """Return per-path maximum drawdowns, computed once per bundle."""
    cached = paths._cache.get("max_drawdowns")  # noqa: SLF001
    if cached is None:
        cached = _max_drawdowns(paths.data)
        paths._cache["max_drawdowns"] = cached  # noqa: SLF001
    return cached


def _max_drawdowns(data: FloatArray) -> FloatArray:
    """Return the maximum drawdown of each wealth path column."""
    running_max = np.maximum.accumulate(data, axis=0)
    drawdowns = (data - running_max) / running_max
    return np.ascontiguousarray(drawdowns.min(axis=0), dtype=np.float64)


def _distribution_stats(
    values: FloatArray,
    *,
    percentiles: tuple[float, ...] = _PERCENTILES,
) -> dict[str, float]:
    """Summarize a 1D sample with distribution keys."""
    result = {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": _sample_std(values),
    }
    for percentile in percentiles:
        result[f"percentile_{int(percentile)}"] = float(
            np.percentile(values, percentile),
        )
    return result


def _sample_std(values: FloatArray) -> float:
    """Return the sample standard deviation, or NaN for fewer than two values."""
    if values.size < _STD_MIN_OBSERVATIONS:
        return float("nan")
    return float(np.std(values, ddof=1))
