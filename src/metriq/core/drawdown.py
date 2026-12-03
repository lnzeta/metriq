"""Drawdown series, episode boundaries, and drawdown summary statistics.

Two baseline policies are supported:

* ``"running_max"``: compare each price with the running maximum of observed
  prices, so the first observation is always at a high.
* ``"explicit"``: prepend an explicit baseline (the first price, or 1.0 for
  input built from returns), so a loss in the first period is visible.

Episode policies:

* ``"recovery"``: measure an episode through the recovery observation and
  report calendar-day lengths.
* ``"underwater"``: end an episode at the last underwater observation and add
  one day to its length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from metriq.core.returns import looks_like_returns, to_prices
from metriq.core.types import (
    DateArray,
    FloatArray,
    IntArray,
    as_datetime64_ns,
    as_float64_1d,
    as_float64_2d,
)

type BaselinePolicy = Literal["running_max", "explicit"]
type EpisodePolicy = Literal["recovery", "underwater"]


def _as_baseline(policy: str) -> BaselinePolicy:
    """Validate a drawdown baseline policy."""
    if policy not in {"running_max", "explicit"}:
        msg = f"baseline must be 'running_max' or 'explicit', got {policy!r}"
        raise ValueError(msg)
    return "running_max" if policy == "running_max" else "explicit"


def _as_episode_policy(policy: str) -> EpisodePolicy:
    """Validate an episode policy."""
    if policy not in {"recovery", "underwater"}:
        msg = f"policy must be 'recovery' or 'underwater', got {policy!r}"
        raise ValueError(msg)
    return "recovery" if policy == "recovery" else "underwater"


def _forward_fill(values: FloatArray) -> FloatArray:
    """Carry the last observed value forward, leaving a leading gap missing."""
    positions = np.where(np.isnan(values), 0, np.arange(values.size, dtype=np.int64))
    np.maximum.accumulate(positions, out=positions)
    return values[positions]


def _back_forward_fill(values: FloatArray) -> FloatArray:
    """Fill a leading gap with the first observation, then carry values forward."""
    filled = _forward_fill(values)
    if filled.size and np.isnan(filled[0]):
        observed = np.flatnonzero(~np.isnan(filled))
        filled[: observed[0]] = filled[observed[0]]
    return filled


def _forward_filled_rows(values: FloatArray) -> FloatArray:
    """Carry the last observed value forward within every row."""
    positions = np.where(np.isnan(values), 0, np.arange(values.shape[1], dtype=np.intp))
    np.maximum.accumulate(positions, axis=1, out=positions)
    return np.take_along_axis(values, positions, axis=1)


def drawdown_series(
    prices: object,
    *,
    baseline: BaselinePolicy = "running_max",
    from_returns: bool = False,
) -> FloatArray:
    """Calculate a drawdown series from prices.

    Args:
        prices: Price levels aligned with the observations.
        baseline: ``"running_max"`` or ``"explicit"`` baseline policy.
        from_returns: Whether the prices were rebuilt from returns. Only the
            explicit baseline uses this: rebuilt prices start at a known 1.0.

    Returns:
        A drawdown array (values at or below zero) with the same length as
        ``prices``.

    Raises:
        ValueError: If ``baseline`` is unsupported or all prices are missing.
    """
    policy = _as_baseline(baseline)
    values = as_float64_1d(prices, name="prices", allow_empty=True)
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    if policy == "running_max":
        filled = _forward_fill(values)
        running_peak = np.fmax.accumulate(filled)
        with np.errstate(invalid="ignore", divide="ignore"):
            return filled / running_peak - 1.0
    filled = _back_forward_fill(values)
    baseline_value = 1.0 if from_returns else float(filled[0])
    extended = np.concatenate((np.array([baseline_value], dtype=np.float64), filled))
    drawdown = extended / np.maximum.accumulate(extended) - 1.0
    result = drawdown[1:].copy()
    result[~np.isfinite(result)] = 0.0
    result[result == 0] = 0.0
    return result


def max_drawdown_rows(
    prices: object,
    *,
    baseline: BaselinePolicy = "running_max",
    from_returns: bool = False,
) -> FloatArray:
    """Return the maximum drawdown of every row of a price matrix.

    Equivalent to calling :func:`max_drawdown` for each row, without a
    per-row Python loop.  Missing prices are forward-filled per row, matching
    the single-series policy.

    Args:
        prices: ``(n_series, n_obs)`` price levels.
        baseline: ``"running_max"`` or ``"explicit"`` baseline policy.
        from_returns: Whether ``prices`` was rebuilt from returns.

    Returns:
        One maximum drawdown per row; NaN where a row has no observations.

    Raises:
        ValueError: If ``baseline`` is unsupported or the matrix is invalid.
    """
    policy = _as_baseline(baseline)
    values = as_float64_2d(prices, name="prices")
    if policy == "running_max":
        drawdown = _running_max_rows(values)
    else:
        drawdown = _explicit_rows(values, from_returns=from_returns)
    return np.fmin.reduce(drawdown, axis=1)


def _running_max_rows(values: FloatArray) -> FloatArray:
    """Return the running-max drawdown series of every row."""
    if bool(np.isnan(values).any()):
        values = _forward_filled_rows(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        return values / np.fmax.accumulate(values, axis=1) - 1.0


def _explicit_rows(values: FloatArray, *, from_returns: bool) -> FloatArray:
    """Return the explicit-baseline drawdown series of every row."""
    first = np.argmax(~np.isnan(values), axis=1)
    first_values = values[np.arange(values.shape[0]), first]
    filled = _forward_filled_rows(values)
    leading = np.arange(values.shape[1]) < first[:, None]
    if bool(leading.any()):
        filled[leading] = np.broadcast_to(first_values[:, None], filled.shape)[leading]
    baseline = np.ones(values.shape[0], dtype=np.float64) if from_returns else first_values
    peaks = np.maximum.accumulate(filled, axis=1)
    np.maximum(baseline[:, None], peaks, out=peaks)
    with np.errstate(invalid="ignore", divide="ignore"):
        drawdown = filled / peaks - 1.0
    drawdown[~np.isfinite(drawdown)] = 0.0
    drawdown[drawdown == 0.0] = 0.0
    return drawdown


@dataclass(frozen=True, slots=True, eq=False)
class DrawdownEpisodes:
    """Structured drawdown episodes.

    Indices refer to the original drawdown array.  ``depth`` is a fraction
    (negative), not a percentage; adapters scale it for display.
    """

    start_indices: IntArray
    valley_indices: IntArray
    end_indices: IntArray
    start_dates: DateArray
    valley_dates: DateArray
    end_dates: DateArray
    length_days: IntArray
    depth: FloatArray
    clean_depth: FloatArray | None = None

    def __len__(self) -> int:
        """Return the number of episodes."""
        return int(self.start_indices.size)

    @property
    def start(self) -> DateArray:
        """Episode start dates (alias for ``start_dates``)."""
        return self.start_dates

    @property
    def valley(self) -> DateArray:
        """Episode valley dates (alias for ``valley_dates``)."""
        return self.valley_dates

    @property
    def end(self) -> DateArray:
        """Episode end dates (alias for ``end_dates``)."""
        return self.end_dates

    @property
    def length(self) -> IntArray:
        """Episode lengths in days (alias for ``length_days``)."""
        return self.length_days


@dataclass(frozen=True, slots=True, eq=False)
class DrawdownResult:
    """A drawdown series together with its episodes."""

    series: FloatArray
    dates: DateArray
    episodes: DrawdownEpisodes


def _empty_episodes(*, include_clean_depth: bool) -> DrawdownEpisodes:
    """Return an empty episode bundle."""
    return DrawdownEpisodes(
        start_indices=np.empty(0, dtype=np.int64),
        valley_indices=np.empty(0, dtype=np.int64),
        end_indices=np.empty(0, dtype=np.int64),
        start_dates=np.empty(0, dtype="datetime64[ns]"),
        valley_dates=np.empty(0, dtype="datetime64[ns]"),
        end_dates=np.empty(0, dtype="datetime64[ns]"),
        length_days=np.empty(0, dtype=np.int64),
        depth=np.empty(0, dtype=np.float64),
        clean_depth=np.empty(0, dtype=np.float64) if include_clean_depth else None,
    )


def _trim_leading_missing(drawdown: FloatArray) -> tuple[FloatArray, int]:
    """Trim leading NaNs, returning the trimmed array and its offset."""
    observed = np.flatnonzero(~np.isnan(drawdown))
    if observed.size == 0:
        return np.empty(0, dtype=np.float64), 0
    offset = int(observed[0])
    return drawdown[offset:], offset


def _pair_starts_ends(starts: IntArray, ends: IntArray, size: int) -> tuple[IntArray, IntArray]:
    """Pair episode starts with the next available end (or the series end)."""
    paired_ends = np.empty(starts.size, dtype=np.int64)
    pointer = 0
    for position, start in enumerate(starts):
        while pointer < ends.size and ends[pointer] < start:
            pointer += 1
        if pointer < ends.size:
            paired_ends[position] = ends[pointer]
            pointer += 1
        else:
            paired_ends[position] = size - 1
    return starts, paired_ends


def _episode_minimum(window: FloatArray) -> tuple[int, float]:
    """Return the relative valley index and minimum value of an episode window."""
    if bool(np.isnan(window).all()):
        return 0, float("nan")
    index = int(np.nanargmin(window))
    return index, float(window[index])


def _clean_depth(window: FloatArray) -> float:
    """Return the 99% quantile-cleaned drawdown depth for a window."""
    observed = -window[~np.isnan(window)]
    if observed.size == 0:
        return float("nan")
    quantile = float(np.quantile(observed, 0.99))
    kept = window[window > -quantile]
    if kept.size == 0:
        return float("nan")
    return float(np.nanmin(kept))


def drawdown_episodes(
    drawdown: object,
    dates: object,
    *,
    policy: EpisodePolicy = "recovery",
    include_clean_depth: bool = False,
    require_transition: bool = False,
) -> DrawdownEpisodes:
    """Identify drawdown episodes and their boundary statistics.

    Leading missing observations are trimmed; interior gaps are treated as
    underwater. Dates are required because episode lengths are calendar days.

    Args:
        drawdown: Drawdown series (values at or below zero).
        dates: Strictly increasing dates aligned with ``drawdown``.
        policy: ``"recovery"`` (recovery-inclusive end, day span) or
            ``"underwater"`` (last underwater end, inclusive day count).
        include_clean_depth: Include the 99% quantile-cleaned depth.
        require_transition: Require an episode to begin after a zero drawdown
            observation. With ``False`` (the default) a sample that begins
            underwater reports the opening episode; the underwater detail table
            instead drops every episode in that case.

    Returns:
        A :class:`DrawdownEpisodes` bundle.

    Raises:
        ValueError: If ``policy`` is unsupported.
    """
    episode_policy = _as_episode_policy(policy)
    values = as_float64_1d(drawdown, name="drawdown", allow_empty=True, allow_all_nan=True)
    dates_array = as_datetime64_ns(dates, n_obs=values.size, allow_empty=True)
    trimmed, offset = _trim_leading_missing(values)
    if trimmed.size == 0:
        return _empty_episodes(include_clean_depth=include_clean_depth)
    zero = trimmed == 0
    previous_zero = np.concatenate((np.array([False]), zero[:-1]))
    start_mask = ~zero & previous_zero
    end_mask = zero & ~previous_zero
    starts = np.flatnonzero(start_mask).astype(np.int64)
    ends = np.flatnonzero(end_mask).astype(np.int64)
    if require_transition and starts.size == 0:
        return _empty_episodes(include_clean_depth=include_clean_depth)
    if trimmed[0] < 0 and (starts.size == 0 or starts[0] != 0):
        starts = np.concatenate((np.array([0], dtype=np.int64), starts))
    if starts.size == 0:
        return _empty_episodes(include_clean_depth=include_clean_depth)
    if episode_policy == "underwater":
        ends = ends - 1
    starts, ends = _pair_starts_ends(starts, ends, trimmed.size)
    valley = np.empty(starts.size, dtype=np.int64)
    depth = np.empty(starts.size, dtype=np.float64)
    clean = np.empty(starts.size, dtype=np.float64) if include_clean_depth else None
    for position, (start, end) in enumerate(zip(starts, ends, strict=True)):
        window = trimmed[start : end + 1]
        relative, minimum = _episode_minimum(window)
        valley[position] = start + relative
        depth[position] = minimum
        if clean is not None:
            clean[position] = _clean_depth(window)
    absolute_starts = starts + offset
    absolute_ends = ends + offset
    absolute_valleys = valley + offset
    start_dates = dates_array[absolute_starts]
    end_dates = dates_array[absolute_ends]
    valley_dates = dates_array[absolute_valleys]
    day_spans = (end_dates.astype("datetime64[D]") - start_dates.astype("datetime64[D]")).astype(
        np.int64
    )
    length_days = day_spans + 1 if episode_policy == "underwater" else day_spans
    return DrawdownEpisodes(
        start_indices=absolute_starts,
        valley_indices=absolute_valleys,
        end_indices=absolute_ends,
        start_dates=start_dates,
        valley_dates=valley_dates,
        end_dates=end_dates,
        length_days=length_days.astype(np.int64),
        depth=depth,
        clean_depth=clean,
    )


def drawdown_result(
    prices: object,
    dates: object,
    *,
    baseline: BaselinePolicy = "running_max",
    episode_policy: EpisodePolicy = "recovery",
    include_clean_depth: bool = False,
    from_returns: bool = False,
) -> DrawdownResult:
    """Calculate a drawdown series and its episodes.

    Args:
        prices: Price levels.
        dates: Strictly increasing dates aligned with ``prices``.
        baseline: Drawdown series baseline policy.
        episode_policy: Episode boundary policy.
        include_clean_depth: Include the 99% quantile-cleaned depth.
        from_returns: Whether ``prices`` was rebuilt from returns.

    Returns:
        A :class:`DrawdownResult` bundle.
    """
    series = drawdown_series(prices, baseline=baseline, from_returns=from_returns)
    dates_array = as_datetime64_ns(dates, n_obs=series.size, allow_empty=True)
    episodes = drawdown_episodes(
        series,
        dates_array,
        policy=episode_policy,
        include_clean_depth=include_clean_depth,
    )
    return DrawdownResult(series=series, dates=dates_array, episodes=episodes)


@dataclass(frozen=True, slots=True, eq=False)
class DrawdownSummary:
    """Aggregate statistics for a set of drawdown episodes."""

    max_drawdown: float
    start: np.datetime64
    valley: np.datetime64
    end: np.datetime64
    longest_days: int
    avg_drawdown: float
    avg_days: int


def drawdown_summary(episodes: DrawdownEpisodes) -> DrawdownSummary | None:
    """Summarize drawdown episodes for report tables.

    Args:
        episodes: Drawdown episodes.

    Returns:
        A :class:`DrawdownSummary`, or ``None`` when there are no episodes.
    """
    if len(episodes) == 0:
        return None
    deepest = int(np.argmin(episodes.depth))
    return DrawdownSummary(
        max_drawdown=float(episodes.depth[deepest]),
        start=episodes.start_dates[deepest],
        valley=episodes.valley_dates[deepest],
        end=episodes.end_dates[deepest],
        longest_days=int(np.max(episodes.length_days)),
        avg_drawdown=float(np.mean(episodes.depth)),
        avg_days=int(np.round(np.mean(episodes.length_days))),
    )


def max_drawdown(
    prices: object,
    *,
    baseline: BaselinePolicy = "running_max",
    from_returns: bool = False,
) -> float:
    """Return the maximum drawdown (the most negative value of the series).

    Args:
        prices: Price levels.
        baseline: Drawdown series baseline policy.
        from_returns: Whether ``prices`` was rebuilt from returns.

    Returns:
        The maximum drawdown as a negative fraction, or NaN for empty input.
    """
    series = drawdown_series(prices, baseline=baseline, from_returns=from_returns)
    observed = series[~np.isnan(series)]
    if observed.size == 0:
        return float("nan")
    return float(observed.min())


def avg_drawdown(episodes: DrawdownEpisodes) -> float:
    """Return the mean episode depth.

    Args:
        episodes: Drawdown episodes.

    Returns:
        The mean depth as a negative fraction, or NaN when there are no
        episodes.
    """
    observed = episodes.depth[~np.isnan(episodes.depth)]
    return float(observed.mean()) if observed.size else float("nan")


def avg_drawdown_days(episodes: DrawdownEpisodes) -> float:
    """Return the mean episode length in calendar days.

    Args:
        episodes: Drawdown episodes.

    Returns:
        The mean length, or NaN when there are no episodes.
    """
    return float(episodes.length_days.mean()) if episodes.length_days.size else float("nan")


def auto_drawdown_series(values: object) -> FloatArray:
    """Calculate a drawdown series from returns or prices using automatic detection.

    A sample with a negative value or a maximum below one is read as returns
    and rebuilt into a price index starting at 1.0; anything else is read as
    price levels.  Infinities are replaced by NaN and missing observations are
    carried forward.

    Args:
        values: Prices or simple returns.

    Returns:
        A drawdown array aligned with the input.
    """
    array = np.array(
        as_float64_1d(
            values,
            name="values",
            allow_empty=True,
            allow_all_nan=True,
            allow_infinity=True,
        ),
        dtype=np.float64,
        copy=True,
    )
    array[np.isinf(array)] = np.nan
    if array.size == 0:
        return np.empty(0, dtype=np.float64)
    if looks_like_returns(array):
        prices = to_prices(array, start=1.0, nan_policy="zero")
        return drawdown_series(prices, baseline="explicit", from_returns=True)
    return drawdown_series(array, baseline="explicit")


def auto_max_drawdown(values: object) -> float:
    """Return the maximum drawdown of a returns-or-prices sample.

    Args:
        values: Prices or simple returns.

    Returns:
        The maximum drawdown as a negative fraction, or 0.0 for an empty
        sample.
    """
    series = auto_drawdown_series(values)
    if series.size == 0:
        return 0.0
    return float(np.nanmin(series))
