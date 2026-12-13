"""Structured drawdown result for the official API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from metriq.core import drawdown as core_drawdown

if TYPE_CHECKING:
    from metriq.core.drawdown import DrawdownEpisodes, DrawdownSummary
    from metriq.core.types import DateArray, FloatArray


@dataclass(frozen=True, slots=True)
class DrawdownDetail:
    """One drawdown episode in a flat, adapter-friendly form."""

    start: np.datetime64
    valley: np.datetime64
    end: np.datetime64
    length_days: int
    depth: float
    clean_depth: float | None = None

    def length(self) -> int:
        """Alias for :attr:`length_days`."""
        return self.length_days


@dataclass(frozen=True, slots=True)
class DrawdownDuration:
    """The current open drawdown, if any.

    Attributes:
        peak: Date of the high-water mark.
        trough: Date of the lowest point in the open episode.
        depth: Current drawdown as a negative fraction.
        duration_days: Calendar days from the peak to the last observation.
        recovery_fraction: Share of the peak-to-trough decline recovered.
        recovered: Whether the drawdown has recovered.
    """

    peak: np.datetime64
    trough: np.datetime64
    depth: float
    duration_days: float
    recovery_fraction: float
    recovered: bool


@dataclass(frozen=True, slots=True, eq=False)
class Drawdown:
    """A drawdown series with its episodes and summary statistics.

    Attributes:
        series: Drawdown values (at or below zero), aligned with ``dates``.
        dates: Strictly increasing dates aligned with ``series``.
        episodes: Episode boundary arrays produced by the core engine.
        max_drawdown: The most negative value of ``series`` (NaN when empty).
    """

    series: FloatArray
    dates: DateArray
    episodes: DrawdownEpisodes
    max_drawdown: float
    _cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __len__(self) -> int:
        """Return the number of drawdown episodes."""
        return len(self.episodes)

    def summary(self) -> DrawdownSummary | None:
        """Return aggregate episode statistics, or None when there are none."""
        return core_drawdown.drawdown_summary(self.episodes)

    def avg_drawdown(self) -> float:
        """Return the mean episode depth."""
        return core_drawdown.avg_drawdown(self.episodes)

    def avg_length_days(self) -> float:
        """Return the mean episode length in calendar days."""
        return core_drawdown.avg_drawdown_days(self.episodes)

    def longest_length_days(self) -> float:
        """Return the longest episode length in calendar days."""
        length = self.episodes.length
        return float(length.max()) if length.size else float("nan")

    def duration(self) -> DrawdownDuration | None:
        """Return the current open drawdown, or None at a high-water mark."""
        series = self.series
        observed = np.flatnonzero(~np.isnan(series))
        if observed.size == 0:
            return None
        last = int(observed[-1])
        if series[last] >= 0.0:
            return None
        zero = np.flatnonzero(series[: last + 1] == 0.0)
        peak_index = int(zero[-1]) if zero.size else 0
        window = series[peak_index : last + 1]
        trough_index = peak_index + int(np.nanargmin(window))
        trough_depth = float(series[trough_index])
        recovery = 1.0 - series[last] / trough_depth if trough_depth != 0.0 else 1.0
        return DrawdownDuration(
            peak=self.dates[peak_index],
            trough=self.dates[trough_index],
            depth=float(series[last]),
            duration_days=float(
                (
                    self.dates[last].astype("datetime64[D]")
                    - self.dates[peak_index].astype("datetime64[D]")
                ).astype(np.int64)
            ),
            recovery_fraction=float(np.clip(recovery, 0.0, 1.0)),
            recovered=False,
        )

    def _recovery_indices(self) -> np.ndarray:
        """Return the first recovery index after each episode start, or -1.

        One ``searchsorted`` over the zero positions replaces a per-episode
        rescan of the remaining series (O(n + E log n) instead of O(E * n));
        the result is cached for the aggregate accessors.
        """
        cached = self._cache.get("recovery_indices")
        if cached is not None:
            return cached
        starts = self.episodes.start_indices
        indices = np.full(starts.size, -1, dtype=np.int64)
        if starts.size:
            zeros = np.flatnonzero(self.series == 0.0)
            if zeros.size:
                positions = np.searchsorted(zeros, starts + 1)
                found = positions < zeros.size
                indices[found] = zeros[positions[found]]
        self._cache["recovery_indices"] = indices
        return indices

    def _recovered_mask(self) -> np.ndarray:
        """Return a mask of episodes that recovered before the last observation."""
        return self._recovery_indices() >= 0

    def _recovery_dates(self) -> np.ndarray:
        """Return recovery dates, with the last date for open episodes."""
        indices = self._recovery_indices()
        return self.dates[np.where(indices >= 0, indices, self.dates.size - 1)]

    def _peak_dates(self) -> np.ndarray:
        """Return the last high-water date before each episode."""
        starts = self.episodes.start_indices
        peaks = np.maximum(starts - 1, 0)
        return self.dates[peaks]

    def avg_time_to_trough_days(self) -> float:
        """Return the mean peak-to-trough duration in calendar days."""
        episodes = self.episodes
        if not len(episodes):
            return float("nan")
        days = (
            episodes.valley_dates.astype("datetime64[D]")
            - self._peak_dates().astype("datetime64[D]")
        ).astype(np.int64)
        return float(days.mean())

    def avg_recovery_days(self) -> float:
        """Return the mean trough-to-recovery duration in calendar days."""
        episodes = self.episodes
        recovered = self._recovered_mask()
        if not bool(recovered.any()):
            return float("nan")
        days = (
            self._recovery_dates()[recovered].astype("datetime64[D]")
            - episodes.valley_dates[recovered].astype("datetime64[D]")
        ).astype(np.int64)
        return float(days.mean())

    def avg_underwater_days(self) -> float:
        """Return the mean peak-to-recovery duration in calendar days."""
        recovered = self._recovered_mask()
        if not bool(recovered.any()):
            return float("nan")
        days = (
            self._recovery_dates()[recovered].astype("datetime64[D]")
            - self._peak_dates()[recovered].astype("datetime64[D]")
        ).astype(np.int64)
        return float(days.mean())

    def max_recovery_days(self) -> float:
        """Return the longest trough-to-recovery duration in calendar days."""
        episodes = self.episodes
        recovered = self._recovered_mask()
        if not bool(recovered.any()):
            return float("nan")
        days = (
            self._recovery_dates()[recovered].astype("datetime64[D]")
            - episodes.valley_dates[recovered].astype("datetime64[D]")
        ).astype(np.int64)
        return float(days.max())

    def longest_underwater_days(self) -> float:
        """Return the longest peak-to-end duration in calendar days."""
        episodes = self.episodes
        if not len(episodes):
            return float("nan")
        days = (
            self._recovery_dates().astype("datetime64[D]")
            - self._peak_dates().astype("datetime64[D]")
        ).astype(np.int64)
        return float(days.max())

    def details(self) -> tuple[DrawdownDetail, ...]:
        """Return one flat record per episode in episode order."""
        episodes = self.episodes
        clean = episodes.clean_depth
        clean_values: tuple[float | None, ...] = (
            tuple(float(value) for value in clean) if clean is not None else (None,) * len(episodes)
        )
        return tuple(
            DrawdownDetail(
                start=episodes.start[position],
                valley=episodes.valley[position],
                end=episodes.end[position],
                length_days=int(episodes.length[position]),
                depth=float(episodes.depth[position]),
                clean_depth=clean_values[position],
            )
            for position in range(len(episodes))
        )
