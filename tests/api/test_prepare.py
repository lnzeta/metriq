"""Preparation boundary tests: kinds, validation, and pandas laziness."""

from __future__ import annotations

import sys
from typing import cast

import numpy as np
import pandas as pd
import pytest

import metriq as mq

pytestmark = pytest.mark.unit

PRICES = np.array([100.0, 101.0, 99.0, 103.0, 102.0, 105.0, 104.0, 108.0])


def make_dates(n_obs: int) -> np.ndarray:
    """Return consecutive calendar dates as ``datetime64[ns]``."""
    start = np.datetime64("2024-01-01", "D")
    return (start + np.arange(n_obs)).astype("datetime64[ns]")


def test_numpy_input_requires_dates() -> None:
    """Numpy input without dates is rejected."""
    with pytest.raises(ValueError, match="dates are required"):
        mq.metrics([1.0, 2.0])


def test_numpy_input_accepts_datetime_and_epoch_day_dates() -> None:
    """Datetime64 and integer epoch-day dates normalize identically."""
    dates = make_dates(PRICES.size)
    epoch_days = dates.astype("datetime64[D]").astype(np.int64)
    from_dates = mq.metrics(PRICES, dates=dates)
    from_days = mq.metrics(PRICES, dates=epoch_days)
    np.testing.assert_array_equal(from_dates.dates, from_days.dates)
    assert from_dates.dates.dtype == np.dtype("datetime64[ns]")
    assert from_dates.kind == "prices"
    assert from_dates.name is None


def test_prepared_views_are_consistent_and_read_only(prices: np.ndarray, dates: np.ndarray) -> None:
    """Prices input exposes returns derived from prices and frozen arrays."""
    prepared = mq.metrics(prices, dates=dates, kind="prices", name="NAV")
    np.testing.assert_array_equal(prepared.values, prices)
    np.testing.assert_array_equal(prepared.prices(), prices)
    assert np.isnan(prepared.returns()[0])
    np.testing.assert_allclose(prepared.returns()[1:], prices[1:] / prices[:-1] - 1.0)
    assert prepared.n_obs == prices.size
    assert len(prepared) == prices.size
    assert prepared.name == "NAV"
    arrays = (
        prepared.values,  # noqa: PD011
        prepared.prices(),
        prepared.returns(),
        prepared.dates,
    )
    for array in arrays:
        assert not array.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        prepared.values[0] = 1.0  # noqa: PD011


def test_returns_input_rebuilds_prices_from_one() -> None:
    """Returns input keeps the returns and reconstructs a price path from 1.0."""
    returns = np.array([-0.02, 0.01, 0.03])
    dates = make_dates(returns.size)
    prepared = mq.metrics(returns, dates=dates, kind="returns")
    np.testing.assert_array_equal(prepared.returns(), returns)
    np.testing.assert_allclose(prepared.prices(), np.cumprod(1.0 + returns))
    assert prepared.kind == "returns"


def test_auto_kind_detects_prices_and_returns() -> None:
    """Auto kind follows the core non-positive heuristic."""
    dates = make_dates(3)
    assert mq.metrics([1.0, 2.0, 3.0], dates=dates, kind="auto").kind == "prices"
    assert mq.metrics([0.01, -0.02, 0.03], dates=dates, kind="auto").kind == "returns"
    # All-positive returns are indistinguishable from a price level.
    assert mq.metrics([0.01, 0.02, 0.03], dates=dates, kind="auto").kind == "prices"


def test_explicit_kind_wins_over_detection() -> None:
    """An explicit kind overrides the auto heuristic."""
    dates = make_dates(3)
    prepared = mq.metrics([1.0, 2.0, 3.0], dates=dates, kind="returns")
    assert prepared.kind == "returns"
    np.testing.assert_allclose(prepared.prices(), np.cumprod([2.0, 3.0, 4.0]))


def test_prepared_accepts_interior_missing_values() -> None:
    """NaN observations are preserved, not filled."""
    dates = make_dates(4)
    prepared = mq.metrics([100.0, np.nan, 102.0, 101.0], dates=dates, kind="prices")
    assert np.isnan(prepared.returns()[1])
    assert np.isnan(prepared.returns()[2])


def test_single_and_two_row_series_prepare() -> None:
    """Short samples prepare and yield undefined metrics instead of raising."""
    one = mq.metrics([100.0], dates=make_dates(1), kind="prices")
    assert one.n_obs == 1
    assert np.isnan(one.volatility())
    two = mq.metrics([100.0, 101.0], dates=make_dates(2), kind="prices")
    assert two.n_obs == 2
    assert two.total_return() == pytest.approx(0.01)


def test_rf_scalar_and_series_are_stored() -> None:
    """Scalar and per-period risk-free rates are kept on the prepared series."""
    dates = make_dates(PRICES.size)
    scalar = mq.metrics(PRICES, dates=dates, kind="prices", rf=0.02)
    assert scalar.rf == 0.02
    series = np.linspace(0.0, 0.01, PRICES.size)
    with_series = mq.metrics(PRICES, dates=dates, kind="prices", rf=series)
    assert isinstance(with_series.rf, np.ndarray)
    assert not with_series.rf.flags.writeable
    np.testing.assert_allclose(with_series.rf, series)


def test_annualization_is_recorded() -> None:
    """Annualization is stored and affects annualized metrics."""
    dates = make_dates(PRICES.size)
    daily = mq.metrics(PRICES, dates=dates, kind="prices", annualization=252)
    monthly = mq.metrics(PRICES, dates=dates, kind="prices", annualization=12)
    assert daily.annualization == 252
    assert monthly.annualization == 12
    assert monthly.volatility() == pytest.approx(daily.volatility() * np.sqrt(12 / 252))


@pytest.mark.parametrize(
    ("data", "dates", "match"),
    [
        ([], [], "must not be empty"),
        ([np.nan, np.nan, np.nan], list(make_dates(3)), "entirely NaN"),
        ([1.0, np.inf, 2.0], list(make_dates(3)), "infinity"),
        ([[1.0, 2.0]], None, "must be 1D"),
        (["a", "b", "c"], list(make_dates(3)), "integer or floating"),
    ],
)
def test_data_validation_failures(data: object, dates: object, match: str) -> None:
    """Invalid samples fail with a strict message."""
    with pytest.raises((TypeError, ValueError), match=match):
        mq.metrics(data, dates=dates)


@pytest.mark.parametrize(
    "dates",
    [
        make_dates(3)[::-1],
        np.array(["2024-01-01", "2024-01-01", "2024-01-02"], dtype="datetime64[ns]"),
        np.array(["2024-01-01", "NaT", "2024-01-03"], dtype="datetime64[ns]"),
    ],
)
def test_date_validation_failures(dates: np.ndarray) -> None:
    """Non-monotonic, duplicate, and missing dates are rejected."""
    with pytest.raises(ValueError, match=r"strictly increasing|NaT"):
        mq.metrics([1.0, 2.0, 3.0], dates=dates)


def test_date_length_mismatch_fails() -> None:
    """Dates must align with values."""
    with pytest.raises(ValueError, match="does not match"):
        mq.metrics([1.0, 2.0, 3.0], dates=make_dates(2))


@pytest.mark.parametrize("kind", ["bogus", "price", ""])
def test_bad_kind_fails(kind: str) -> None:
    """Only auto, prices, and returns are accepted."""
    with pytest.raises(ValueError, match="kind must be"):
        mq.metrics([1.0, 2.0], dates=make_dates(2), kind=kind)


@pytest.mark.parametrize("annualization", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_annualization_fails(annualization: float) -> None:
    """Annualization must be finite and positive."""
    with pytest.raises(ValueError, match="annualization must be finite and positive"):
        mq.metrics([1.0, 2.0], dates=make_dates(2), annualization=annualization)


@pytest.mark.parametrize(
    "rf",
    [float("nan"), float("inf"), [0.01, 0.02], np.full(3, np.nan)],
)
def test_bad_rf_fails(rf: object) -> None:
    """Risk-free rates must be finite and aligned."""
    with pytest.raises((TypeError, ValueError)):
        mq.metrics([1.0, 2.0, 3.0], dates=make_dates(3), rf=rf)


def test_non_string_name_fails() -> None:
    """Names must be strings."""
    with pytest.raises(TypeError, match="name must be a string"):
        mq.metrics([1.0, 2.0], dates=make_dates(2), name=cast("str", 5))


def test_pandas_series_uses_index_and_name() -> None:
    """A pandas Series is converted from its DatetimeIndex and name."""
    series = pd.Series(PRICES, index=pd.date_range("2024-01-01", periods=PRICES.size), name="NAV")
    prepared = mq.metrics(series)
    np.testing.assert_array_equal(prepared.values, PRICES)
    np.testing.assert_array_equal(prepared.dates, series.index.to_numpy(dtype="datetime64[ns]"))
    assert prepared.name == "NAV"
    assert prepared.kind == "prices"


def test_pandas_explicit_name_and_nullable_dtype() -> None:
    """Nullable pandas floats convert to NaN and an explicit name wins."""
    index = pd.date_range("2024-01-01", periods=3)
    series = pd.Series([1.0, None, 3.0], index=index, dtype="Float64", name=7)
    prepared = mq.metrics(series, name="custom")
    assert prepared.name == "custom"
    assert np.isnan(prepared.values[1])  # noqa: PD011
    assert prepared.kind == "prices"


def test_pandas_series_rejects_non_numeric_dtypes() -> None:
    """Bool/string/datetime/timedelta/complex pandas dtypes are rejected.

    Regression: conversion to float64 happened before the dtype-kind check,
    so these were silently coerced (unlike the numpy path).
    """
    index = pd.date_range("2024-01-01", periods=3)
    rejected = [
        pd.Series([True, True, True], index=index),
        pd.Series(["100", "101", "102"], index=index),
        pd.Series(pd.to_timedelta(["1D", "2D", "3D"]), index=index),
        pd.Series(
            np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[D]"),
            index=index,
        ),
        pd.Series([1 + 0j, 2 + 0j, 3 + 0j], index=index),
        pd.Series([True, None, True], index=index, dtype="boolean"),
    ]
    for series in rejected:
        with pytest.raises(TypeError, match="integer or floating"):
            mq.metrics(series)
    # Nullable integer stays accepted with the same semantics as numpy ints.
    nullable_int = pd.Series([100, None, 102], index=index, dtype="Int64")
    prepared = mq.metrics(nullable_int)
    assert np.isnan(prepared.values[1])  # noqa: PD011


def test_excess_returns_view_is_read_only_and_cache_safe() -> None:
    """excess_returns() is frozen; mutating it cannot poison the cache."""
    prepared = mq.metrics(PRICES, dates=make_dates(PRICES.size), kind="prices", rf=0.02)
    excess = prepared.excess_returns()
    assert not excess.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        excess[0] = 999.0
    assert prepared.excess_returns() is excess


def test_drawdown_results_are_cached() -> None:
    """Repeated drawdown() calls return the memoized object per options."""
    prepared = mq.metrics(PRICES, dates=make_dates(PRICES.size), kind="prices")
    first = prepared.drawdown()
    assert prepared.drawdown() is first
    assert prepared.drawdown(baseline="explicit") is not first
    assert not first.series.flags.writeable


def test_scalar_parameters_reject_bool_and_string() -> None:
    """annualization/rf reject bool/str; a 0-d array rf is a valid scalar."""
    dates = make_dates(3)
    values = [100.0, 101.0, 102.0]
    truthy = True
    with pytest.raises(TypeError, match="annualization must be a numeric scalar"):
        mq.metrics(values, dates=dates, annualization=cast("float", "252"))
    with pytest.raises(TypeError, match="annualization must be a numeric scalar"):
        mq.metrics(values, dates=dates, annualization=cast("float", truthy))
    with pytest.raises(TypeError, match="rf must be a numeric scalar"):
        mq.metrics(values, dates=dates, rf=cast("float", "0.05"))
    with pytest.raises(TypeError, match="rf must be a numeric scalar"):
        mq.metrics(values, dates=dates, rf=cast("float", truthy))
    scalar = mq.metrics(values, dates=dates, rf=np.array(0.05))
    plain = mq.metrics(values, dates=dates, rf=0.05)
    assert scalar.rf == plain.rf


def test_masked_array_inputs_are_rejected() -> None:
    """Masked observations are never silently unmasked into real data."""
    masked = np.ma.masked_array([100.0, 101.0, 102.0], mask=[True, False, False])
    with pytest.raises(TypeError, match="MaskedArray"):
        mq.metrics(masked, dates=make_dates(3), kind="prices")
    masked_dates = np.ma.masked_array(make_dates(3), mask=[True, False, False])
    with pytest.raises(TypeError, match="MaskedArray"):
        mq.metrics([100.0, 101.0, 102.0], dates=masked_dates, kind="prices")


def test_epoch_day_overflow_is_value_error() -> None:
    """Epoch days beyond datetime64[ns] raise ValueError, not OverflowError."""
    with pytest.raises(ValueError, match="out of range"):
        mq.metrics([100.0, 101.0, 102.0], dates=np.array([200000, 200001, 200002]))


def test_pandas_input_rejects_explicit_dates() -> None:
    """Dates are taken from the index, never supplied separately."""
    series = pd.Series([1.0, 2.0], index=pd.date_range("2024-01-01", periods=2))
    with pytest.raises(ValueError, match="dates must not be supplied"):
        mq.metrics(series, dates=make_dates(2))


def test_pandas_timezone_aware_index_is_rejected() -> None:
    """Timezone-aware indexes have no unambiguous calendar semantics here."""
    series = pd.Series(
        [1.0, 2.0],
        index=pd.date_range("2024-01-01", periods=2, tz="Europe/Paris"),
    )
    with pytest.raises(ValueError, match="timezone-naive"):
        mq.metrics(series)


def test_pandas_non_datetime_index_is_rejected() -> None:
    """A pandas Series must carry a DatetimeIndex."""
    series = pd.Series([1.0, 2.0], index=[0, 1])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        mq.metrics(series)


def test_pandas_dataframe_is_rejected() -> None:
    """DataFrames are handled by iterating columns, not as a group input."""
    frame = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2))
    with pytest.raises(TypeError, match="DataFrame"):
        mq.metrics(frame)


def test_pandas_nat_index_is_rejected() -> None:
    """Missing timestamps are rejected rather than dropped."""
    index = pd.DatetimeIndex([pd.Timestamp("2024-01-01"), pd.NaT])
    with pytest.raises(ValueError, match="NaT"):
        mq.metrics(pd.Series([1.0, 2.0], index=index))


def test_pandas_non_numeric_values_are_rejected() -> None:
    """Non-numeric pandas values fail conversion."""
    series = pd.Series(["a", "b"], index=pd.date_range("2024-01-01", periods=2))
    with pytest.raises((TypeError, ValueError)):
        mq.metrics(series)


def test_monthly_dates_are_supported() -> None:
    """Calendar-month dates prepare and expose a calendar CAGR."""
    index = pd.date_range("2024-01-31", periods=6, freq="ME")
    series = pd.Series(np.linspace(100.0, 110.0, 6), index=index)
    prepared = mq.metrics(series)
    assert prepared.n_obs == 6
    assert np.isfinite(prepared.cagr())


def test_pandas_module_detection_without_loaded_pandas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pandas detection returns None when the caller has not loaded pandas."""
    from metriq.api.metrics import _pandas_module  # noqa: PLC0415

    monkeypatch.delitem(sys.modules, "pandas", raising=False)
    assert _pandas_module() is None


@pytest.mark.parametrize(
    "index",
    [
        pd.DatetimeIndex(["2024-01-03", "2024-01-02", "2024-01-01"]),
        pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-02"]),
    ],
)
def test_pandas_index_must_be_strictly_increasing(index: pd.DatetimeIndex) -> None:
    """Pandas indexes follow the same monotonicity and duplicate rules."""
    with pytest.raises(ValueError, match="strictly increasing"):
        mq.metrics(pd.Series([1.0, 2.0, 3.0], index=index))


def test_numpy_input_rejects_timezone_aware_pandas_dates() -> None:
    """Timezone-aware pandas date objects are rejected for numpy input too."""
    dates = pd.date_range("2024-01-01", periods=2, tz="UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        mq.metrics([1.0, 2.0], dates=dates)
