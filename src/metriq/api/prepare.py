"""Strict preparation boundary for the official API.

pandas is imported lazily and only when a pandas object is already loaded by
the caller; importing :mod:`metriq` never imports pandas.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from metriq.api.prepared import Prepared, RfValue
from metriq.core.types import (
    DateArray,
    FloatArray,
    as_datetime64_ns,
    as_float64_1d,
    as_kind,
    detect_kind,
)

if TYPE_CHECKING:
    from types import ModuleType

_DEFAULT_ANNUALIZATION = 252.0


def _pandas_module() -> ModuleType | None:
    """Return pandas when the caller already imported it, without importing it."""
    if "pandas" not in sys.modules:
        return None
    import pandas as pd  # noqa: PLC0415

    return pd


def _from_pandas_series(
    data: Any,
    dates: object | None,
    name: str | None,
    pd: ModuleType,
) -> tuple[FloatArray, DateArray, str | None]:
    """Convert a pandas Series with a timezone-naive DatetimeIndex."""
    if dates is not None:
        msg = "dates must not be supplied together with a pandas Series"
        raise ValueError(msg)
    index = data.index
    if not isinstance(index, pd.DatetimeIndex):
        msg = f"pandas input must have a DatetimeIndex, got {type(index).__name__}"
        raise TypeError(msg)
    if index.tz is not None:
        msg = f"pandas input must have a timezone-naive DatetimeIndex, got {index.tz}"
        raise ValueError(msg)
    values = as_float64_1d(
        data.to_numpy(dtype=np.float64, na_value=np.nan),
        name="data",
    )
    dates_array = as_datetime64_ns(index.to_numpy(dtype="datetime64[ns]"), n_obs=values.size)
    series_name = data.name if isinstance(data.name, str) else None
    return values, dates_array, series_name if name is None else name


def _coerce_input(
    data: object,
    dates: object | None,
    name: str | None,
) -> tuple[FloatArray, DateArray, str | None]:
    """Normalize numpy or pandas input into values, dates, and an inferred name."""
    pd = _pandas_module()
    if pd is not None and isinstance(data, pd.Series):
        return _from_pandas_series(data, dates, name, pd)
    if pd is not None and isinstance(data, pd.DataFrame):
        msg = "pandas DataFrame input is not supported; pass one column Series at a time"
        raise TypeError(msg)
    values = as_float64_1d(data, name="data")
    if dates is None:
        msg = "dates are required for numpy input"
        raise ValueError(msg)
    if pd is not None and isinstance(dates, pd.DatetimeIndex) and dates.tz is not None:
        msg = f"dates must be timezone-naive, got {dates.tz}"
        raise ValueError(msg)
    dates_array = as_datetime64_ns(dates, n_obs=values.size)
    return values, dates_array, name


def prepare(
    data: object,
    *,
    dates: object | None = None,
    kind: str = "auto",
    annualization: float = _DEFAULT_ANNUALIZATION,
    rf: float | object = 0.0,
    name: str | None = None,
) -> Prepared:
    """Validate a price or return series and record its preparation facts.

    Numpy 1D input requires explicit ``dates``.  A pandas ``Series`` must carry
    a timezone-naive ``DatetimeIndex``; pandas is imported lazily only when it
    was already loaded by the caller.

    ``kind="auto"`` follows the core heuristic: a sample with any value at or
    below zero is treated as returns, otherwise as prices.  All-positive return
    series are indistinguishable from price levels under this rule, so pass an
    explicit ``kind`` when the semantics are known.

    Args:
        data: Price levels or simple returns (numpy array-like or pandas
            ``Series``).
        dates: Strictly increasing ``datetime64`` dates or integer epoch days.
        kind: ``"auto"``, ``"prices"``, or ``"returns"``.
        annualization: Periods per year.
        rf: Annualized scalar risk-free rate or a per-period rate series.
        name: Optional series label.

    Returns:
        A validated, immutable :class:`~metriq.api.prepared.Prepared`.

    Raises:
        TypeError: If the input is a pandas ``DataFrame`` or an unsupported
            dtype.
        ValueError: If the data, dates, kind, annualization, or risk-free rate
            is invalid.
    """
    values, dates_array, inferred_name = _coerce_input(data, dates, name)
    resolved = detect_kind(values) if kind == "auto" else as_kind(kind)
    return Prepared(
        values=values,
        dates=dates_array,
        kind=resolved,
        annualization=annualization,
        rf=cast("RfValue", rf),
        name=inferred_name,
    )
