"""Structured drawdown result for the official API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from metriq.core.drawdown import DrawdownEpisodes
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

    @property
    def length(self) -> int:
        """Alias for :attr:`length_days`."""
        return self.length_days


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

    def __len__(self) -> int:
        """Return the number of drawdown episodes."""
        return len(self.episodes)

    @property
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
