"""Lazy scalar metric namespace for prepared series."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

from metriq.api.registry import METRIC_SPECS

if TYPE_CHECKING:
    from collections.abc import Iterable

    from metriq.api.prepared import Prepared
    from metriq.api.registry import MetricFunction

METRIC_FUNCTIONS: dict[str, MetricFunction] = {spec.name: spec.function for spec in METRIC_SPECS}

METRIC_NAMES: tuple[str, ...] = tuple(METRIC_FUNCTIONS)


class Metrics(Mapping[str, float]):
    """Lazy metric namespace for one prepared series.

    Accessing an attribute or item computes that metric once and caches it on
    this namespace; nothing is computed eagerly.
    """

    def __init__(self, prepared: Prepared, values: dict[str, float] | None = None) -> None:
        """Bind the namespace to a prepared series and an optional value cache."""
        self._prepared = prepared
        self._cache: dict[str, float] = {} if values is None else values

    @property
    def prepared(self) -> Prepared:
        """The prepared series this namespace reads from."""
        return self._prepared

    def __getitem__(self, name: str) -> float:
        """Compute and cache one metric by name."""
        function = METRIC_FUNCTIONS.get(name)
        if function is None:
            msg = f"unknown metric {name!r}; expected one of {', '.join(METRIC_NAMES)}"
            raise KeyError(msg)
        if name not in self._cache:
            self._cache[name] = float(function(self._prepared))
        return self._cache[name]

    def __getattr__(self, name: str) -> float:
        """Expose metrics as attributes."""
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(str(exc.args[0])) from None

    def __iter__(self) -> Iterator[str]:
        """Iterate over every known metric name in registry order."""
        return iter(METRIC_NAMES)

    def __len__(self) -> int:
        """Return the number of known metrics."""
        return len(METRIC_NAMES)

    def __dir__(self) -> list[str]:
        """Include metric names in interactive completion."""
        return sorted({*object.__dir__(self), *METRIC_NAMES})

    def select(self, names: Iterable[str] | None = None) -> dict[str, float]:
        """Return metrics as a mapping in the requested order.

        Args:
            names: Metric names in output order; ``None`` selects all metrics.

        Returns:
            A new dictionary of computed metric values.

        Raises:
            TypeError: If ``names`` is a string or contains a non-string.
            ValueError: If a name is unknown or repeated.
        """
        if names is None:
            requested = list(METRIC_NAMES)
        elif isinstance(names, str):
            msg = "names must be an iterable of metric names, not a string"
            raise TypeError(msg)
        else:
            requested = list(names)
        selected: dict[str, float] = {}
        for name in requested:
            if not isinstance(name, str):
                msg = f"metric names must be strings, got {type(name).__name__}"
                raise TypeError(msg)
            if name in selected:
                msg = f"duplicate metric name {name!r}"
                raise ValueError(msg)
            selected[name] = self[name]
        return selected
