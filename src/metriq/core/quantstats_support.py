"""Numpy helpers for the table compatibility adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from metriq.core import metrics as core_metrics
from metriq.core.types import DateArray, FloatArray, IntArray, as_datetime64_ns, as_float64_1d

if TYPE_CHECKING:
    from metriq.core.montecarlo import MonteCarloPaths

type PeriodLabel = Literal["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"]

_IQR = 1.5
_PERCENT = 100.0


def _values(values: object) -> FloatArray:
    """Return a lenient 1D float sample."""
    return as_float64_1d(values, allow_empty=True, allow_all_nan=True)


def rolling_rank(values: object, window: int) -> FloatArray:
    """Return the pandas-style percentile rank in a trailing window."""
    sample = _values(values)
    if window < 1:
        msg = f"window must be positive, got {window}"
        raise ValueError(msg)
    result = np.full(sample.size, np.nan, dtype=np.float64)
    if sample.size == 0:
        return result
    padded = np.concatenate((np.full(window - 1, np.nan), sample))
    windows = sliding_window_view(padded, window)
    chunk_rows = max(1, min(4096, 4_194_304 // window))
    for start in range(0, sample.size, chunk_rows):
        stop = min(start + chunk_rows, sample.size)
        chunk = windows[start:stop]
        valid = ~np.isnan(chunk)
        counts = valid.sum(axis=1)
        last_index = window - 1 - np.argmax(valid[:, ::-1], axis=1)
        last = chunk[np.arange(stop - start), last_index]
        less = np.count_nonzero(valid & (chunk < last[:, None]), axis=1)
        equal = np.count_nonzero(valid & (chunk == last[:, None]), axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ranks = (less + 0.5 * (equal + 1.0)) / counts * _PERCENT
        result[start:stop] = np.where(counts > 0, ranks, np.nan)
    return result


def outliers(values: object, quantile: float = 0.95) -> FloatArray:
    """Return observations strictly above a sample quantile."""
    sample = _values(values)
    if sample.size == 0:
        return sample
    return sample[sample > float(np.nanquantile(sample, quantile))]


def remove_outliers(values: object, quantile: float = 0.95) -> FloatArray:
    """Return observations strictly below a sample quantile."""
    sample = _values(values)
    if sample.size == 0:
        return sample
    return sample[sample < float(np.nanquantile(sample, quantile))]


def outlier_mask(values: object, quantile: float = 0.95) -> np.ndarray:
    """Return a boolean mask for observations above a quantile."""
    sample = _values(values)
    return sample > float(np.nanquantile(sample, quantile))


def remove_outlier_mask(values: object, quantile: float = 0.95) -> np.ndarray:
    """Return a boolean mask for observations below a quantile."""
    sample = _values(values)
    return sample < float(np.nanquantile(sample, quantile))


def log_returns(values: object, *, prices: bool = False) -> FloatArray:
    """Return log returns from prices or simple returns."""
    sample = _values(values)
    if prices:
        result = np.full(sample.size, np.nan, dtype=np.float64)
        if sample.size > 1:
            result[1:] = np.log(sample[1:] / sample[:-1])
        return result
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log1p(sample)


def compare_extra(strategy: object, benchmark: object) -> tuple[FloatArray, list[str]]:
    """Return the multiplier and Won columns."""
    left = _values(strategy)
    right = _values(benchmark)
    multiplier = np.full(left.size, np.nan, dtype=np.float64)
    np.divide(left, right, out=multiplier, where=right != 0.0)
    won = ["+" if first >= second else "-" for first, second in zip(left, right, strict=True)]
    return multiplier, won


def probabilistic_ratio(annualized_base: float, values: object, annualization: float) -> float:
    """Return the probabilistic ratio for a per-period base ratio."""
    from statistics import NormalDist  # noqa: PLC0415

    sample = _values(values)
    observed = sample[~np.isnan(sample)]
    if observed.size < 3:  # noqa: PLR2004
        return float("nan")
    base = annualized_base / float(np.sqrt(annualization))
    skewness = core_metrics.skew(observed)
    raw_kurtosis = core_metrics.kurtosis(observed) + 3.0
    denominator = observed.size - 1
    variance = (1.0 - skewness * base + ((raw_kurtosis - 1.0) / 4.0) * base**2) / denominator
    if variance <= 0.0:
        return float("nan")
    return float(NormalDist().cdf(base / float(np.sqrt(variance))))


def distribution_payload(
    values: object,
    dates: object,
    *,
    compounded: bool = True,
) -> dict[str, dict[str, list[float]]]:
    """Return daily/weekly/monthly/quarterly/yearly outliers."""
    sample = _values(values)
    dates_array = as_datetime64_ns(dates, n_obs=sample.size, allow_empty=True)
    samples: dict[str, FloatArray] = {"Daily": sample}
    samples["Weekly"] = _weekly(sample, dates_array, compounded=compounded)
    samples["Monthly"] = _group(sample, dates_array, "M", compounded=compounded)
    samples["Quarterly"] = _group(sample, dates_array, "Q", compounded=compounded)
    samples["Yearly"] = _group(sample, dates_array, "Y", compounded=compounded)
    result: dict[str, dict[str, list[float]]] = {}
    for label, period_values in samples.items():
        observed = period_values[~np.isnan(period_values)]
        if observed.size == 0:
            result[label] = {"values": [], "outliers": []}
            continue
        q1 = float(np.quantile(observed, 0.25))
        q3 = float(np.quantile(observed, 0.75))
        spread = q3 - q1
        lower = q1 - _IQR * spread
        upper = q3 + _IQR * spread
        keep = (observed >= lower) & (observed <= upper)
        result[label] = {
            "values": observed[keep].tolist(),
            "outliers": observed[~keep].tolist(),
        }
    return result


def _weekly(values: FloatArray, dates: DateArray, *, compounded: bool) -> FloatArray:
    """Aggregate values by Monday-starting ISO week."""
    days = dates.astype("datetime64[D]").astype(np.int64)
    offset = (days + 3) % 7
    week_start = days - offset
    return _aggregate(values, week_start, compounded=compounded)


def _group(
    values: FloatArray,
    dates: DateArray,
    period: Literal["M", "Q", "Y"],
    *,
    compounded: bool,
) -> FloatArray:
    """Aggregate values by calendar month, quarter, or year."""
    if period == "M":
        codes = dates.astype("datetime64[M]").astype(np.int64)
    elif period == "Q":
        months = dates.astype("datetime64[M]").astype(np.int64)
        codes = months // 3
    else:
        codes = dates.astype("datetime64[Y]").astype(np.int64)
    return _aggregate(values, codes, compounded=compounded)


def _aggregate(values: FloatArray, codes: IntArray, *, compounded: bool) -> FloatArray:
    """Aggregate values into contiguous code groups."""
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    starts = np.concatenate(([0], np.flatnonzero(codes[1:] != codes[:-1]) + 1))
    ends = np.concatenate((starts[1:] - 1, [values.size - 1]))
    result = np.full(starts.size, np.nan, dtype=np.float64)
    for position, (start, end) in enumerate(zip(starts, ends, strict=True)):
        chunk = values[start : end + 1]
        observed = chunk[~np.isnan(chunk)]
        if observed.size == 0:
            continue
        result[position] = (
            float(np.prod(1.0 + observed) - 1.0) if compounded else float(observed.sum())
        )
    return result


def montecarlo_return_paths(paths: MonteCarloPaths) -> tuple[FloatArray, FloatArray]:
    """Convert cumulative wealth paths into cumulative return paths."""
    return paths.data - 1.0, paths.original - 1.0


def montecarlo_terminal_stats(values: object) -> dict[str, float]:
    """Return the full MonteCarloResult terminal-value statistics."""
    sample = _values(values)
    observed = sample[~np.isnan(sample)]
    if observed.size == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "percentile_5": float("nan"),
            "percentile_25": float("nan"),
            "percentile_75": float("nan"),
            "percentile_95": float("nan"),
        }
    return {
        "min": float(np.min(observed)),
        "max": float(np.max(observed)),
        "mean": float(np.mean(observed)),
        "median": float(np.median(observed)),
        "std": float(np.std(observed, ddof=1)) if observed.size > 1 else float("nan"),
        "percentile_5": float(np.percentile(observed, 5)),
        "percentile_25": float(np.percentile(observed, 25)),
        "percentile_75": float(np.percentile(observed, 75)),
        "percentile_95": float(np.percentile(observed, 95)),
    }


def montecarlo_distribution(values: object) -> dict[str, float]:
    """Return the Monte Carlo summary statistics."""
    sample = _values(values)
    observed = sample[~np.isnan(sample)]
    if observed.size == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "percentile_5": float("nan"),
            "percentile_95": float("nan"),
        }
    return {
        "min": float(np.min(observed)),
        "max": float(np.max(observed)),
        "mean": float(np.mean(observed)),
        "median": float(np.median(observed)),
        "std": float(np.std(observed, ddof=1)) if observed.size > 1 else float("nan"),
        "percentile_5": float(np.percentile(observed, 5)),
        "percentile_95": float(np.percentile(observed, 95)),
    }


def log_return_std(values: object) -> float:
    """Return the sample standard deviation of log returns."""
    sample = _values(values)
    observed = sample[~np.isnan(sample)]
    if observed.size < 2:  # noqa: PLR2004
        return float("nan")
    return float(np.std(np.log1p(observed), ddof=1))
