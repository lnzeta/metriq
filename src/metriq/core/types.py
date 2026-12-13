"""Immutable bundles and strict validation helpers for the numpy core.

The core engine is deliberately total at the array level: scalar metric helpers
return ``nan`` for samples that are too short or entirely missing.  Bundles and
the batch entry points, which mark the package boundary, are strict: they reject
empty, all-NaN, infinite, non-monotonic, or duplicate inputs instead of filling
gaps silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.float64]
type DateArray = npt.NDArray[np.datetime64]
type IntArray = npt.NDArray[np.int64]
type BoolArray = npt.NDArray[np.bool_]
type Kind = Literal["prices", "returns"]

VALID_KINDS: frozenset[str] = frozenset({"prices", "returns"})


def as_float64_1d(
    values: object,
    *,
    name: str = "values",
    allow_empty: bool = False,
    allow_all_nan: bool = False,
    allow_infinity: bool = False,
) -> FloatArray:
    """Convert ``values`` to a contiguous 1D float64 array.

    Args:
        values: Array-like numeric input of one dimension.
        name: Input name used in error messages.
        allow_empty: Accept a zero-length input instead of raising.
        allow_all_nan: Accept an input whose values are all NaN instead of raising.
        allow_infinity: Accept infinite values instead of raising.

    Returns:
        A 1D float64 array (a view when the input is already float64 and contiguous).

    Raises:
        TypeError: If the input dtype is not integer or floating point.
        ValueError: If the input is not 1D, contains infinity, is empty while
            disallowed, or is entirely NaN while disallowed.
    """
    if isinstance(values, np.ma.MaskedArray):
        msg = f"{name} must be a plain numpy array, got MaskedArray"
        raise TypeError(msg)
    array = np.asarray(values)
    if array.ndim != 1:
        msg = f"{name} must be 1D, got shape {array.shape}"
        raise ValueError(msg)
    if array.dtype.kind not in "iuf":
        msg = f"{name} must be integer or floating dtype, got {array.dtype}"
        raise TypeError(msg)
    result = np.ascontiguousarray(array, dtype=np.float64)
    if not allow_empty and result.size == 0:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    if not allow_infinity and np.isinf(result).any():
        msg = f"{name} must not contain infinity"
        raise ValueError(msg)
    if not allow_all_nan and result.size > 0 and bool(np.isnan(result).all()):
        msg = f"{name} must not be entirely NaN"
        raise ValueError(msg)
    return result


def as_float64_2d(values: object, *, name: str = "values") -> FloatArray:
    """Convert ``values`` to a C-contiguous 2D float64 array.

    Args:
        values: Array-like numeric input of two dimensions.
        name: Input name used in error messages.

    Returns:
        A C-contiguous 2D float64 array.

    Raises:
        TypeError: If the input dtype is not integer or floating point.
        ValueError: If the input is not 2D, has no rows or columns, contains
            infinity, or has an entirely NaN row.
    """
    if isinstance(values, np.ma.MaskedArray):
        msg = f"{name} must be a plain numpy array, got MaskedArray"
        raise TypeError(msg)
    array = np.asarray(values)
    if array.ndim != 2:  # noqa: PLR2004
        msg = f"{name} must be 2D, got shape {array.shape}"
        raise ValueError(msg)
    if array.dtype.kind not in "iuf":
        msg = f"{name} must be integer or floating dtype, got {array.dtype}"
        raise TypeError(msg)
    result = np.ascontiguousarray(array, dtype=np.float64)
    if result.shape[0] == 0 or result.shape[1] == 0:
        msg = f"{name} must have at least one row and one column, got {result.shape}"
        raise ValueError(msg)
    if np.isinf(result).any():
        msg = f"{name} must not contain infinity"
        raise ValueError(msg)
    if bool(np.isnan(result).all(axis=1).any()):
        msg = f"{name} must not contain an entirely NaN row"
        raise ValueError(msg)
    return result


def as_datetime64_ns(
    dates: object,
    *,
    n_obs: int | None = None,
    name: str = "dates",
    allow_empty: bool = False,
    require_increasing: bool = True,
) -> DateArray:
    """Normalize dates to strictly increasing ``datetime64[ns]``.

    ``datetime64`` input of any unit is converted to nanoseconds.  Integer input
    is interpreted as epoch days (UTC), matching the documented core contract.

    Args:
        dates: ``datetime64`` array-like or integer epoch days.
        n_obs: Expected number of dates, or ``None`` to skip the length check.
        name: Input name used in error messages.
        allow_empty: Accept a zero-length input instead of raising.
        require_increasing: Require strictly increasing, duplicate-free dates.

    Returns:
        A contiguous 1D ``datetime64[ns]`` array.

    Raises:
        TypeError: If the input dtype is neither datetime64 nor integer.
        ValueError: If the input is not 1D, empty while disallowed, contains
            NaT, has the wrong length, or is not strictly increasing.
    """
    if isinstance(dates, np.ma.MaskedArray):
        msg = f"{name} must be a plain numpy array, got MaskedArray"
        raise TypeError(msg)
    array = np.asarray(dates)
    if array.ndim != 1:
        msg = f"{name} must be 1D, got shape {array.shape}"
        raise ValueError(msg)
    if array.size == 0:
        if allow_empty:
            return np.empty(0, dtype="datetime64[ns]")
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    result = _convert_to_datetime64_ns(array, name)
    if np.isnat(result).any():
        msg = f"{name} must not contain NaT"
        raise ValueError(msg)
    if n_obs is not None and result.size != n_obs:
        msg = f"{name} length {result.size} does not match values length {n_obs}"
        raise ValueError(msg)
    if (
        require_increasing
        and result.size > 1
        and not bool(np.all(np.diff(result.astype(np.int64)) > 0))
    ):
        msg = f"{name} must be strictly increasing without duplicates"
        raise ValueError(msg)
    return np.ascontiguousarray(result)


def _convert_to_datetime64_ns(array: np.ndarray, name: str) -> DateArray:
    """Convert a datetime64/integer array to ``datetime64[ns]``.

    Raises:
        TypeError: If the dtype is neither datetime64 nor integer.
        ValueError: If the converted dates fall outside the ns range.
    """
    if array.dtype.kind == "M":
        try:
            return np.asarray(array.astype("datetime64[ns]"))
        except OverflowError as exc:
            msg = f"{name} out of range for datetime64[ns] (1678-2262)"
            raise ValueError(msg) from exc
    if array.dtype.kind in "iu":
        if array.dtype.kind == "u" and bool((array > np.iinfo(np.int64).max).any()):
            msg = f"{name} out of range for datetime64[ns] (1678-2262)"
            raise ValueError(msg)
        try:
            converted = array.astype(np.int64).astype("datetime64[D]").astype("datetime64[ns]")
        except OverflowError as exc:
            msg = f"{name} out of range for datetime64[ns] (1678-2262)"
            raise ValueError(msg) from exc
        return np.asarray(converted)
    msg = f"{name} must be datetime64 or integer epoch days, got {array.dtype}"
    raise TypeError(msg)


def as_scalar_float(value: object, *, name: str = "value") -> float:
    """Convert a numeric scalar to ``float``.

    Accepts Python/numpy integer and floating scalars and 0-d arrays.
    Booleans, strings, complex values, masked arrays, and non-scalar
    arrays are rejected with ``TypeError`` instead of silently coercing
    (``float(True)``, ``float("0.05")``) at scalar parameters.

    Args:
        value: Candidate scalar.
        name: Input name used in error messages.

    Returns:
        The scalar as a Python float.

    Raises:
        TypeError: If the value is not an integer/floating scalar or 0-d array.
    """
    if isinstance(value, np.ma.MaskedArray):
        msg = f"{name} must be a plain numpy array, got MaskedArray"
        raise TypeError(msg)
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iuf":
        msg = f"{name} must be a numeric scalar, got {value!r}"
        raise TypeError(msg)
    return float(array.item())


def as_kind(kind: str) -> Kind:
    """Validate and narrow a series kind string.

    Args:
        kind: ``"prices"`` or ``"returns"``.

    Returns:
        The validated kind.

    Raises:
        ValueError: If ``kind`` is not a supported series kind.
    """
    if kind not in VALID_KINDS:
        msg = f"kind must be 'prices' or 'returns', got {kind!r}"
        raise ValueError(msg)
    return "prices" if kind == "prices" else "returns"


def detect_kind(values: object) -> Kind:
    """Detect whether a sample holds price levels or simple returns.

    The heuristic is conservative: a sample is treated as returns when any
    observed value is at or below zero, because price levels must be strictly
    positive throughout this package.  A strictly positive sample is treated
    as prices; an all-positive return series is indistinguishable from a price
    level under this rule, so callers that know the kind should pass it
    explicitly.

    Args:
        values: A 1D or 2D integer or floating array-like.

    Returns:
        ``"returns"`` or ``"prices"``.

    Raises:
        TypeError: If the input dtype is not integer or floating point.
        ValueError: If the input is not 1D/2D or is entirely NaN.
    """
    if isinstance(values, np.ma.MaskedArray):
        msg = "values must be a plain numpy array, got MaskedArray"
        raise TypeError(msg)
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        msg = f"values must be integer or floating dtype, got {array.dtype}"
        raise TypeError(msg)
    if array.ndim not in (1, 2):
        msg = f"values must be 1D or 2D, got shape {array.shape}"
        raise ValueError(msg)
    observed = array[~np.isnan(array)]
    if observed.size == 0:
        msg = "values must not be entirely NaN"
        raise ValueError(msg)
    return "returns" if bool((observed <= 0).any()) else "prices"


def _read_only(array: FloatArray | DateArray) -> None:
    """Mark an array read-only in place."""
    array.setflags(write=False)


@dataclass(frozen=True, slots=True, eq=False)
class SeriesData:
    """Validated immutable values, optional dates, and an explicit kind."""

    values: FloatArray
    dates: DateArray | None = None
    kind: Kind = "prices"
    name: str | None = None

    def __post_init__(self) -> None:
        """Validate and freeze the contained arrays."""
        values = as_float64_1d(self.values)
        frozen_values = np.array(values, dtype=np.float64, copy=True, order="C")
        dates = None
        if self.dates is not None:
            dates = np.array(
                as_datetime64_ns(self.dates, n_obs=frozen_values.size),
                copy=True,
                order="C",
            )
        if self.name is not None and not isinstance(self.name, str):
            msg = f"name must be a string or None, got {type(self.name)!r}"
            raise TypeError(msg)
        _read_only(frozen_values)
        if dates is not None:
            _read_only(dates)
        object.__setattr__(self, "values", frozen_values)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "kind", as_kind(self.kind))

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return int(self.values.size)

    @property
    def has_dates(self) -> bool:
        """Whether the bundle carries dates."""
        return self.dates is not None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedData:
    """A validated series plus the preparation facts the engine needs."""

    series: SeriesData
    annualization: float = 252.0
    rf: float = 0.0

    def __post_init__(self) -> None:
        """Validate preparation facts."""
        if not np.isfinite(self.annualization) or self.annualization <= 0:
            msg = f"annualization must be finite and positive, got {self.annualization}"
            raise ValueError(msg)
        if not np.isfinite(self.rf):
            msg = f"rf must be finite, got {self.rf}"
            raise ValueError(msg)

    @property
    def values(self) -> FloatArray:
        """The prepared values."""
        return self.series.values

    @property
    def dates(self) -> DateArray | None:
        """The prepared dates, when present."""
        return self.series.dates

    @property
    def kind(self) -> Kind:
        """The prepared series kind."""
        return self.series.kind

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self.series.n_obs
