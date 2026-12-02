"""Numpy helpers for the timeseries compatibility adapter.

The helpers keep bootstrap sampling, underwater drawdowns, path summaries, and
tail statistics in the core so the adapter only formats pandas containers.
"""

from __future__ import annotations

import numpy as np

from metriq.core.types import FloatArray, as_float64_1d

_MIN_OBSERVATIONS = 2


def _values(values: object) -> FloatArray:
    """Return a lenient 1D float sample."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def var_cov_var_normal(
    portfolio_value: float,
    confidence: float,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> float:
    """Return the variance-covariance normal Value at Risk."""
    from statistics import NormalDist  # noqa: PLC0415

    alpha = NormalDist(mu, sigma).inv_cdf(1.0 - confidence)
    return portfolio_value - portfolio_value * (alpha + 1.0)


def value_at_risk(returns: object, sigma: float = 2.0) -> float:
    """Return the mean-minus-sigma-dispersion Value at Risk."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size < _MIN_OBSERVATIONS:
        return float("nan")
    return float(observed.mean() - sigma * observed.std(ddof=1))


def underwater(returns: object) -> FloatArray:
    """Return the drawdown from the running peak, counting 1.0 as a peak."""
    values = _values(returns)
    factors = np.where(np.isnan(values), 1.0, 1.0 + values)
    path = np.cumprod(factors)
    peaks = np.maximum.accumulate(np.maximum(path, 1.0))
    return path / peaks - 1.0


def _recovery_index(drawdown: FloatArray, valley: int) -> int:
    """Return the first recovered index at or after a valley."""
    tail = np.flatnonzero(drawdown[valley:] >= 0.0)
    return int(valley + tail[0]) if tail.size else -1


def max_drawdown_indices(drawdown: object) -> tuple[int, int, int]:
    """Return peak, valley, and recovery indices for a drawdown series."""
    values = _values(drawdown)
    if values.size == 0:
        return -1, -1, -1
    valley = int(np.nanargmin(values))
    peak_candidates = np.flatnonzero(values[:valley] >= 0.0)
    peak = int(peak_candidates[-1]) if peak_candidates.size else 0
    recovery = _recovery_index(values, valley)
    return peak, valley, recovery


def _trim_drawdown(
    drawdown: FloatArray,
    positions: np.ndarray,
    peak: int,
    recovery: int,
) -> tuple[FloatArray, np.ndarray]:
    """Remove one drawdown episode."""
    first = 1 if drawdown[peak] >= 0.0 else 0
    if recovery >= 0:
        remove = np.arange(peak, recovery + 1)[first:-1]
        return np.delete(drawdown, remove), np.delete(positions, remove)
    drawdown = drawdown[: peak + 1]
    positions = positions[: peak + 1]
    if first == 0:
        drawdown = drawdown[:-1]
        positions = positions[:-1]
    return drawdown, positions


def top_drawdown_indices(returns: object, top: int = 10) -> list[tuple[int, int, int]]:
    """Return up to ``top`` drawdown peak/valley/recovery index triples."""
    if top < 1:
        msg = f"top must be positive, got {top}"
        raise ValueError(msg)
    values = underwater(returns)
    if values.size == 0:
        return []
    positions = np.arange(values.size)
    drawdown = values.copy()
    result: list[tuple[int, int, int]] = []
    for _ in range(top):
        finite = drawdown[~np.isnan(drawdown)]
        if finite.size == 0 or float(finite.min()) >= 0.0:
            break
        peak, valley, recovery = max_drawdown_indices(drawdown)
        result.append(
            (
                int(positions[peak]),
                int(positions[valley]),
                int(positions[recovery]) if recovery >= 0 else -1,
            )
        )
        drawdown, positions = _trim_drawdown(drawdown, positions, peak, recovery)
    return result


def drawdown_depth(drawdown: object, index: int) -> float:
    """Return the depth at an index as a non-negative fraction."""
    values = _values(drawdown)
    return float(-values[index])


def bootstrap_indices(
    n_obs: int,
    *,
    n_samples: int = 1000,
    seed: int | None = None,
) -> np.ndarray:
    """Return bootstrap sample indices with shape ``(n_samples, n_obs)``."""
    if n_obs < 1:
        msg = f"n_obs must be positive, got {n_obs}"
        raise ValueError(msg)
    if n_samples < 1:
        msg = f"n_samples must be positive, got {n_samples}"
        raise ValueError(msg)
    generator = np.random.default_rng(seed)
    return generator.integers(0, n_obs, size=(n_samples, n_obs))


def simulate_paths(
    values: object,
    num_days: int,
    *,
    num_samples: int = 1000,
    random_seed: int | None = None,
) -> FloatArray:
    """Draw bootstrap return paths with shape ``(num_samples, num_days)``."""
    sample = _values(values)
    if sample.size == 0:
        msg = "simulate_paths requires at least one observation"
        raise ValueError(msg)
    if num_days < 0 or num_samples < 1:
        msg = "num_days must be non-negative and num_samples positive"
        raise ValueError(msg)
    generator = np.random.RandomState(random_seed)
    indices = generator.randint(0, sample.size, size=(num_samples, num_days))
    return sample[indices]


def summarize_paths(
    samples: object,
    cone_std: object = (1.0, 1.5, 2.0),
    starting_value: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Return cone standard deviations and cumulative path bounds.

    Returns:
        A pair ``(stds, bounds)`` where ``bounds`` has columns ordered as
        ``+std, -std`` for each requested standard deviation.
    """
    paths = np.asarray(samples, dtype=np.float64)
    if paths.ndim != 2:  # noqa: PLR2004
        msg = f"samples must be 2D, got shape {paths.shape}"
        raise ValueError(msg)
    stds = np.atleast_1d(np.asarray(cone_std, dtype=np.float64))
    cumulative = np.cumprod(1.0 + paths, axis=1) * starting_value
    mean = cumulative.mean(axis=0)
    spread = cumulative.std(axis=0)
    bounds = np.empty((cumulative.shape[1], stds.size * 2), dtype=np.float64)
    for position, value in enumerate(stds):
        bounds[:, 2 * position] = mean + spread * value
        bounds[:, 2 * position + 1] = mean - spread * value
    return stds, bounds


def distribution_stats(values: object) -> dict[str, float]:
    """Return the bootstrap summary dictionary."""
    sample = _values(values)
    if sample.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "5%": float("nan"),
            "25%": float("nan"),
            "75%": float("nan"),
            "95%": float("nan"),
            "IQR": float("nan"),
        }
    return {
        "mean": float(np.mean(sample)),
        "median": float(np.median(sample)),
        "std": float(np.std(sample)),
        "5%": float(np.percentile(sample, 5)),
        "25%": float(np.percentile(sample, 25)),
        "75%": float(np.percentile(sample, 75)),
        "95%": float(np.percentile(sample, 95)),
        "IQR": float(np.subtract.reduce(np.percentile(sample, [75, 25]))),
    }


def scipy_skew(values: object) -> float:
    """Return the biased Fisher-Pearson skewness."""
    sample = _values(values)
    observed = sample[~np.isnan(sample)]
    if observed.size < 1:
        return float("nan")
    centered = observed - observed.mean()
    second = float(np.mean(centered**2))
    third = float(np.mean(centered**3))
    if second == 0.0:
        return float("nan")
    return float(third / second**1.5)


def scipy_kurtosis(values: object) -> float:
    """Return the biased Fisher excess kurtosis."""
    sample = _values(values)
    observed = sample[~np.isnan(sample)]
    if observed.size < 1:
        return float("nan")
    centered = observed - observed.mean()
    second = float(np.mean(centered**2))
    fourth = float(np.mean(centered**4))
    if second == 0.0:
        return float("nan")
    return float(fourth / second**2 - 3.0)


def normalize_path(returns: object, starting_value: float = 1.0) -> FloatArray:
    """Return a compounded normalized price path."""
    values = _values(returns)
    factors = np.where(np.isnan(values), 1.0, 1.0 + values)
    return np.cumprod(factors) * starting_value


def drawdown_depth_percent(drawdown: object, index: int) -> float:
    """Return a drawdown depth as a non-negative percentage."""
    return -_values(drawdown)[index] * 100.0


def window_bounds(position: int, window: int) -> tuple[int, int]:
    """Return inclusive-exclusive bounds for a rolling regression window."""
    return position - window, position + 1


def nan_fraction(values: object) -> float:
    """Return the share of missing values in an array."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(np.count_nonzero(np.isnan(array)) / array.size)


def rolling_span(window: int) -> int:
    """Return the inclusive observation count used by rolling beta calculations."""
    return window + 1


def common_sense_ratio(returns: object, annual_return: float) -> float:
    """Return the tail-ratio times one-plus-annual-return."""
    from metriq.core.metrics import tail_ratio  # noqa: PLC0415

    return tail_ratio(returns) * (1.0 + annual_return)


def normalize_relative(returns: object, starting_value: float = 1.0) -> FloatArray:
    """Return ``starting_value * returns / first_observed_return``."""
    values = _values(returns)
    observed = values[~np.isnan(values)]
    if observed.size == 0 or observed[0] == 0.0:
        return np.full(values.size, np.nan, dtype=np.float64)
    return values / observed[0] * starting_value
