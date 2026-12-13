"""Strict validation and immutable bundle tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from metriq.core.types import (
    DateArray,
    Kind,
    PreparedData,
    SeriesData,
    as_datetime64_ns,
    as_float64_1d,
    as_float64_2d,
    as_kind,
    as_scalar_float,
    detect_kind,
)

pytestmark = pytest.mark.unit


def test_as_float64_1d_converts_integer_input() -> None:
    """Integer input becomes contiguous float64."""
    result = as_float64_1d([1, 2, 3])
    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    assert result.tolist() == [1.0, 2.0, 3.0]


def test_as_float64_1d_returns_contiguous_float_input() -> None:
    """An already valid float array is passed through."""
    values = np.array([1.5, np.nan])
    assert as_float64_1d(values) is values


@pytest.mark.parametrize(
    "values",
    [[[1.0, 2.0]], np.array(1.0), np.array([[1.0]])],
)
def test_as_float64_1d_rejects_non_1d(values: object) -> None:
    """Only one-dimensional input is accepted."""
    with pytest.raises(ValueError, match="must be 1D"):
        as_float64_1d(values)


def test_as_float64_1d_rejects_non_numeric_dtype() -> None:
    """Strings are not silently coerced."""
    with pytest.raises(TypeError, match="integer or floating"):
        as_float64_1d(["1", "2"])


def test_as_float64_1d_rejects_empty() -> None:
    """Empty input is rejected unless explicitly allowed."""
    with pytest.raises(ValueError, match="must not be empty"):
        as_float64_1d([])
    assert as_float64_1d([], allow_empty=True).size == 0


def test_as_float64_1d_rejects_infinity() -> None:
    """Infinite values never enter the engine."""
    with pytest.raises(ValueError, match="infinity"):
        as_float64_1d([1.0, np.inf])


def test_as_float64_1d_rejects_all_nan() -> None:
    """An entirely missing sample is rejected unless explicitly allowed."""
    with pytest.raises(ValueError, match="entirely NaN"):
        as_float64_1d([np.nan, np.nan])
    result = as_float64_1d([np.nan, np.nan], allow_all_nan=True)
    assert np.isnan(result).all()


def test_as_float64_2d_validates_and_copies_to_c_order() -> None:
    """Two-dimensional input is validated and made C-contiguous."""
    values = np.arange(12, dtype=np.int64).reshape(3, 4)
    result = as_float64_2d(values)
    assert result.shape == (3, 4)
    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    transposed = np.array([[1.0, 2.0], [3.0, 4.0]]).T
    assert as_float64_2d(transposed).flags.c_contiguous


@pytest.mark.parametrize(
    "values",
    [np.array([1.0, 2.0]), np.ones((2, 2, 2))],
)
def test_as_float64_2d_rejects_non_2d(values: object) -> None:
    """Only two-dimensional input is accepted."""
    with pytest.raises(ValueError, match="must be 2D"):
        as_float64_2d(values)


def test_as_float64_2d_rejects_non_numeric_dtype() -> None:
    """Object/string matrices are rejected."""
    with pytest.raises(TypeError, match="integer or floating"):
        as_float64_2d([["a", "b"]])


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_as_float64_2d_rejects_empty_shapes(shape: tuple[int, int]) -> None:
    """Both dimensions must be non-empty."""
    with pytest.raises(ValueError, match="at least one row and one column"):
        as_float64_2d(np.empty(shape))


def test_as_float64_2d_rejects_infinity() -> None:
    """Infinite matrix entries are rejected."""
    with pytest.raises(ValueError, match="infinity"):
        as_float64_2d([[1.0, np.inf]])


def test_as_float64_2d_rejects_all_nan_row() -> None:
    """A fully missing row is invalid."""
    with pytest.raises(ValueError, match="entirely NaN row"):
        as_float64_2d([[1.0, np.nan], [np.nan, np.nan]])


def test_as_datetime64_ns_accepts_datetime_units() -> None:
    """Datetime64 input of any unit normalizes to nanoseconds."""
    result = as_datetime64_ns(np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[D]"))
    assert result.dtype == np.dtype("datetime64[ns]")
    assert result[0] == np.datetime64("2024-01-02T00:00:00.000000000")


def test_as_datetime64_ns_accepts_epoch_days() -> None:
    """Integer input is interpreted as epoch days."""
    result = as_datetime64_ns(np.array([0, 1], dtype=np.int64))
    assert result[0] == np.datetime64("1970-01-01", "ns")
    assert result[1] == np.datetime64("1970-01-02", "ns")


def test_as_datetime64_ns_rejects_other_dtypes() -> None:
    """Floats are not interpreted as dates."""
    with pytest.raises(TypeError, match="datetime64 or integer"):
        as_datetime64_ns([1.0, 2.0])


def test_as_datetime64_ns_rejects_non_1d() -> None:
    """Date arrays must be one-dimensional."""
    with pytest.raises(ValueError, match="must be 1D"):
        as_datetime64_ns(np.array([["2024-01-01"]], dtype="datetime64[D]"))


def test_as_datetime64_ns_rejects_empty_by_default() -> None:
    """Empty dates are rejected unless allowed."""
    with pytest.raises(ValueError, match="must not be empty"):
        as_datetime64_ns([], name="dates")
    assert as_datetime64_ns([], allow_empty=True).size == 0


def test_as_datetime64_ns_rejects_nat() -> None:
    """NaT values are invalid."""
    with pytest.raises(ValueError, match="NaT"):
        as_datetime64_ns(np.array(["2024-01-01", "NaT"], dtype="datetime64[D]"))


def test_as_datetime64_ns_rejects_length_mismatch() -> None:
    """The date length must match the expected observation count."""
    with pytest.raises(ValueError, match="does not match"):
        as_datetime64_ns(np.array(["2024-01-01"], dtype="datetime64[D]"), n_obs=2)


def test_as_datetime64_ns_rejects_non_monotonic_and_duplicates() -> None:
    """Dates must be strictly increasing."""
    with pytest.raises(ValueError, match="strictly increasing"):
        as_datetime64_ns(np.array(["2024-01-02", "2024-01-01"], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="strictly increasing"):
        as_datetime64_ns(np.array(["2024-01-01", "2024-01-01"], dtype="datetime64[D]"))


def test_as_kind_validates() -> None:
    """The series kind is narrowed and invalid values fail."""
    assert as_kind("prices") == "prices"
    assert as_kind("returns") == "returns"
    with pytest.raises(ValueError, match="kind must be"):
        as_kind("unknown")


def test_series_data_copies_and_freezes_arrays() -> None:
    """SeriesData owns read-only copies of its arrays."""
    values = np.array([1.0, 2.0])
    dates = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    series = SeriesData(values, dates, kind="prices", name="asset")
    assert series.n_obs == 2
    assert series.has_dates
    assert series.dates is not None
    with pytest.raises(ValueError, match="read-only"):
        series.values[0] = 3.0
    with pytest.raises(ValueError, match="read-only"):
        series.dates[0] = np.datetime64("2025-01-01", "ns")
    values[0] = 99.0
    assert series.values[0] == 1.0


def test_series_data_without_dates() -> None:
    """Dates are optional."""
    series = SeriesData(np.array([1.0, 2.0]), kind="returns")
    assert not series.has_dates
    assert series.dates is None
    assert series.kind == "returns"


def test_series_data_rejects_bad_name() -> None:
    """Names must be strings when present."""
    with pytest.raises(TypeError, match="name must be a string"):
        SeriesData(np.array([1.0]), name=cast("str", 1))


def test_series_data_rejects_date_length_mismatch() -> None:
    """Dates are checked against the values length."""
    with pytest.raises(ValueError, match="does not match"):
        SeriesData(np.array([1.0, 2.0]), dates=np.array(["2024-01-01"], dtype="datetime64[D]"))


def test_series_data_rejects_invalid_kind() -> None:
    """Only prices or returns are valid kinds."""
    with pytest.raises(ValueError, match="kind must be"):
        SeriesData(np.array([1.0]), kind=cast("Kind", "other"))


def test_series_data_rejects_empty_and_all_nan() -> None:
    """The strict bundle rejects unusable samples."""
    with pytest.raises(ValueError, match="must not be empty"):
        SeriesData(np.array([]))
    with pytest.raises(ValueError, match="entirely NaN"):
        SeriesData(np.array([np.nan]))


def test_prepared_data_validates_and_delegates() -> None:
    """PreparedData validates its facts and exposes the series."""
    series = SeriesData(
        np.array([100.0, 101.0]),
        dates=cast("DateArray", np.array([0, 1], dtype=np.int64)),
    )
    prepared = PreparedData(series, annualization=12, rf=0.02)
    assert prepared.values is series.values
    assert prepared.dates is series.dates
    assert prepared.kind == "prices"
    assert prepared.n_obs == 2
    assert prepared.annualization == 12
    assert prepared.rf == 0.02
    assert prepared.dates is not None


@pytest.mark.parametrize("annualization", [0.0, -1.0, np.nan, np.inf])
def test_prepared_data_rejects_bad_annualization(annualization: float) -> None:
    """Annualization must be finite and positive."""
    with pytest.raises(ValueError, match="annualization"):
        PreparedData(SeriesData(np.array([1.0])), annualization=annualization)


def test_prepared_data_rejects_bad_rf() -> None:
    """The risk-free rate must be finite."""
    with pytest.raises(ValueError, match="rf must be finite"):
        PreparedData(SeriesData(np.array([1.0])), rf=float("inf"))


def test_detect_kind_uses_non_positive_values_for_returns() -> None:
    """Non-positive observations cannot be price levels."""
    assert detect_kind([100.0, 101.0]) == "prices"
    assert detect_kind([0.01, 0.02]) == "prices"
    assert detect_kind([0.01, 0.0, 0.02]) == "returns"
    assert detect_kind([1.0, -0.5]) == "returns"
    assert detect_kind(np.array([[1.0, 2.0], [3.0, 4.0]])) == "prices"
    assert detect_kind(np.array([[1.0, 2.0], [3.0, -1.0]])) == "returns"


def test_detect_kind_ignores_missing_values() -> None:
    """NaN observations do not decide the kind."""
    assert detect_kind([np.nan, 100.0, np.nan]) == "prices"
    assert detect_kind([np.nan, -0.1, np.nan]) == "returns"


def test_detect_kind_rejects_invalid_samples() -> None:
    """All-missing, non-numeric, and higher-dimensional samples are rejected."""
    with pytest.raises(ValueError, match="entirely NaN"):
        detect_kind([np.nan, np.nan])
    with pytest.raises(TypeError, match="integer or floating"):
        detect_kind(["1", "2"])
    with pytest.raises(ValueError, match="must be 1D or 2D"):
        detect_kind(np.ones((1, 1, 1)))


def test_masked_arrays_rejected_everywhere() -> None:
    """MaskedArray inputs raise TypeError instead of unmasking silently."""
    masked_1d = np.ma.masked_array([1.0, 2.0], mask=[True, False])
    masked_2d = np.ma.masked_array([[1.0, 2.0]], mask=[[True, False]])
    masked_dates = np.ma.masked_array(
        np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"), mask=[True, False]
    )
    with pytest.raises(TypeError, match="MaskedArray"):
        as_float64_1d(masked_1d)
    with pytest.raises(TypeError, match="MaskedArray"):
        as_float64_2d(masked_2d)
    with pytest.raises(TypeError, match="MaskedArray"):
        as_datetime64_ns(masked_dates)
    with pytest.raises(TypeError, match="MaskedArray"):
        detect_kind(masked_1d)
    with pytest.raises(TypeError, match="MaskedArray"):
        as_scalar_float(np.ma.masked_array(0.05), name="rf")


def test_datetime_overflow_is_value_error() -> None:
    """Out-of-range conversions raise ValueError naming the ns range."""
    with pytest.raises(ValueError, match="out of range"):
        as_datetime64_ns(np.array(["3000-01-01"], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="out of range"):
        as_datetime64_ns(np.array([2**63], dtype=np.uint64))
