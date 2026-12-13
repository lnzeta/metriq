"""Calendar engine tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from metriq.core import dates as core_dates
from metriq.core.dates import (
    Frequency,
    dates_in_ns,
    day_differences,
    frequency_codes,
    infer_annualization,
    last_observation_indices,
    month_codes,
    period_end,
    period_start,
    periods_year_fraction,
    quarter_codes,
    shift_months,
    typical_spacing_days,
    week_codes,
    year_codes,
    year_fraction,
    year_fractions,
)

pytestmark = pytest.mark.unit

DATES = np.array(
    [
        "2023-12-29",
        "2024-01-02",
        "2024-01-31",
        "2024-02-01",
        "2024-02-29",
        "2024-03-01",
        "2024-12-31",
    ],
    dtype="datetime64[D]",
)


def test_dates_in_ns_normalizes() -> None:
    """Normalization returns a nanosecond datetime array."""
    result = dates_in_ns(DATES)
    assert result.dtype == np.dtype("datetime64[ns]")
    assert len(result) == len(DATES)


def test_month_and_year_codes() -> None:
    """Month codes are zero-based and years are calendar years."""
    months = month_codes(DATES)
    assert months.tolist() == [
        2023 * 12 + 11,
        2024 * 12,
        2024 * 12,
        2024 * 12 + 1,
        2024 * 12 + 1,
        2024 * 12 + 2,
        2024 * 12 + 11,
    ]
    assert year_codes(DATES).tolist() == [2023, 2024, 2024, 2024, 2024, 2024, 2024]
    assert quarter_codes(DATES).tolist() == [
        months[0] // 3,
        months[1] // 3,
        months[2] // 3,
        months[3] // 3,
        months[4] // 3,
        months[5] // 3,
        months[6] // 3,
    ]


def test_frequency_codes_supports_named_frequencies() -> None:
    """Week, month, year, and quarter codes group dates consistently."""
    assert frequency_codes(DATES, "week").tolist() == week_codes(DATES).tolist()
    assert frequency_codes(DATES, "month").tolist() == month_codes(DATES).tolist()
    assert frequency_codes(DATES, "year").tolist() == year_codes(DATES).tolist()
    assert frequency_codes(DATES, "quarter").tolist() == quarter_codes(DATES).tolist()
    with pytest.raises(ValueError, match="freq must be"):
        frequency_codes(DATES, cast("Frequency", "day"))


def test_period_start_month() -> None:
    """Month starts are the first calendar day."""
    result = period_start(DATES, "month")
    assert result[2] == np.datetime64("2024-01-01", "ns")
    assert result[4] == np.datetime64("2024-02-01", "ns")
    with pytest.raises(ValueError, match="freq must be"):
        period_start(DATES, cast("Frequency", "day"))


def test_period_start_year_and_quarter() -> None:
    """Year and quarter starts use fixed calendar boundaries."""
    assert period_start(DATES, "year")[0] == np.datetime64("2023-01-01", "ns")
    assert period_start(DATES, "quarter")[0] == np.datetime64("2023-10-01", "ns")
    assert period_start(DATES, "quarter")[3] == np.datetime64("2024-01-01", "ns")


def test_period_end_handles_leap_years() -> None:
    """Period ends are inclusive and leap-year aware."""
    result = period_end(DATES, "month")
    assert result[2] == np.datetime64("2024-01-31", "ns")
    assert result[4] == np.datetime64("2024-02-29", "ns")
    assert period_end(DATES, "year")[0] == np.datetime64("2023-12-31", "ns")
    assert period_end(DATES, "quarter")[0] == np.datetime64("2023-12-31", "ns")
    with pytest.raises(ValueError, match="freq must be"):
        period_end(DATES, cast("Frequency", "day"))


def test_period_functions_accept_empty_input() -> None:
    """Empty input yields empty output for every frequency."""
    empty = np.array([], dtype="datetime64[ns]")
    assert period_start(empty, "month").size == 0
    assert period_end(empty, "month").size == 0
    assert frequency_codes(empty, "month").size == 0
    assert frequency_codes(empty, "week").size == 0
    assert last_observation_indices(empty, "month").size == 0
    assert day_differences(empty).size == 0


def test_week_codes_and_week_boundaries() -> None:
    """ISO weeks start Monday and end Sunday, including year boundaries."""
    dates = np.array(
        ["2023-12-31", "2024-01-01", "2024-01-07", "2024-01-08"],
        dtype="datetime64[D]",
    )
    codes = week_codes(dates)
    assert codes[0] < codes[1]
    assert codes[1] == codes[2]
    assert codes[3] > codes[2]
    np.testing.assert_array_equal(
        period_start(dates, "week"),
        np.array(
            ["2023-12-25", "2024-01-01", "2024-01-01", "2024-01-08"],
            dtype="datetime64[ns]",
        ),
    )
    np.testing.assert_array_equal(
        period_end(dates, "week"),
        np.array(
            ["2023-12-31", "2024-01-07", "2024-01-07", "2024-01-14"],
            dtype="datetime64[ns]",
        ),
    )
    assert last_observation_indices(dates, "week").tolist() == [0, 2, 3]


def test_last_observation_indices() -> None:
    """The final observation of each consecutive period is selected."""
    assert last_observation_indices(DATES, "month").tolist() == [0, 2, 4, 5, 6]
    assert last_observation_indices(DATES, "year").tolist() == [0, 6]
    assert last_observation_indices(DATES, "quarter").tolist() == [0, 5, 6]


def test_day_differences() -> None:
    """Day differences align with the input and start at zero."""
    assert day_differences(DATES).tolist() == [0, 4, 29, 1, 28, 1, 305]


def test_year_fraction_uses_365_25_days() -> None:
    """The calendar fraction uses the documented 365.25-day year."""
    start = np.datetime64("2024-01-01", "D")
    end = np.datetime64("2024-12-31", "D")
    assert year_fraction(start, end) == pytest.approx(365 / 365.25)
    assert year_fraction(start, start) == 0.0
    half_day = start + np.timedelta64(12, "h")
    assert year_fraction(start, half_day) == pytest.approx(0.5 / 365.25)
    with pytest.raises(ValueError, match="start cannot be later"):
        year_fraction(end, start)


def test_year_fractions_vectorized() -> None:
    """Vectorized year fractions match the scalar function."""
    starts = np.array(["2024-01-01", "2024-01-01"], dtype="datetime64[D]")
    ends = np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[D]")
    result = year_fractions(starts, ends)
    assert result.tolist() == pytest.approx([1 / 365.25, 2 / 365.25])
    with pytest.raises(ValueError, match="does not match"):
        year_fractions(starts, ends[:1])
    with pytest.raises(ValueError, match="start cannot be later"):
        year_fractions(ends, starts)


def test_periods_year_fraction() -> None:
    """Periods convert to years through the annualization factor."""
    assert periods_year_fraction(126, 252) == 0.5
    with pytest.raises(ValueError, match="annualization"):
        periods_year_fraction(1, 0)


def test_shift_months_clamps_day_of_month() -> None:
    """Month shifts clamp rather than overflow into the next month."""
    assert shift_months(np.array(["2024-01-31"], dtype="datetime64[D]"), 1)[0] == np.datetime64(
        "2024-02-29", "ns"
    )
    assert shift_months(np.array(["2024-03-31"], dtype="datetime64[D]"), -1)[0] == np.datetime64(
        "2024-02-29", "ns"
    )
    assert shift_months(np.array(["2024-01-15"], dtype="datetime64[D]"), -2)[0] == np.datetime64(
        "2023-11-15", "ns"
    )
    assert shift_months([], 1).size == 0


def test_shift_months_rejects_non_integer_months() -> None:
    """Fractional/bool/string month shifts are TypeErrors, not truncations."""
    dates = np.array(["2024-01-15"], dtype="datetime64[D]")
    truthy = True
    with pytest.raises(TypeError, match="months must be an integer"):
        shift_months(dates, cast("int", 1.5))
    with pytest.raises(TypeError, match="months must be an integer"):
        shift_months(dates, cast("int", truthy))


def test_week_codes_match_isocalendar_labels() -> None:
    """Exported ISO week numbers match ``datetime.isocalendar``."""
    dates = np.arange("2019-12-25", "2027-01-10", dtype="datetime64[D]")[::37]
    codes = week_codes(dates)
    for code, day in zip(codes, dates.astype(object), strict=True):
        iso = day.isocalendar()
        assert int(code) - iso[0] * 53 == iso[1]


def test_infer_annualization_aliases() -> None:
    """Daily aliases annualize from the calendar frequency."""
    daily = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[D]")
    business = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        dtype="datetime64[D]",
    )
    weekly = np.array(["2024-01-01", "2024-01-08", "2024-01-15"], dtype="datetime64[D]")
    two_day = np.array(["2024-01-01", "2024-01-03", "2024-01-05"], dtype="datetime64[D]")
    monthly = np.array(["2024-01-31", "2024-02-29", "2024-03-31"], dtype="datetime64[D]")
    quarterly = np.array(["2024-03-31", "2024-06-30", "2024-09-30"], dtype="datetime64[D]")
    yearly = np.array(["2022-12-31", "2023-12-31", "2024-12-31"], dtype="datetime64[D]")
    irregular = np.array(["2024-01-01", "2024-01-02", "2024-02-10"], dtype="datetime64[D]")
    assert infer_annualization(daily) == 252
    assert infer_annualization(business) == 252
    assert infer_annualization(weekly) == 52
    assert infer_annualization(two_day) == 126
    assert infer_annualization(monthly) == 12
    assert infer_annualization(quarterly) == 4
    assert infer_annualization(yearly) == 1
    assert infer_annualization(irregular) is None
    assert infer_annualization(daily, annualization=260) == 260
    assert typical_spacing_days(daily) == 1
    assert typical_spacing_days(monthly) == 30
    assert np.isnan(typical_spacing_days([np.datetime64("2024-01-01")]))
    with pytest.raises(ValueError, match="annualization"):
        infer_annualization(daily, annualization=0)


def test_typical_spacing_business_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """A business index with a long median gap still carries daily spacing."""
    dates = np.array(["2024-01-01", "2024-01-04", "2024-01-08"], dtype="datetime64[D]")
    monkeypatch.setattr(core_dates, "_infer_frequency_alias", lambda _dates: "B")
    assert core_dates.typical_spacing_days(dates) == 1.0


def test_frequency_inference_edge_cases() -> None:
    """Empty, duplicate, and multi-week sequences are handled explicitly."""
    assert core_dates.infer_annualization([]) is None
    assert core_dates.infer_annualization([np.datetime64("2024-01-01")]) is None
    duplicate = np.array(["2024-01-01", "2024-01-01"], dtype="datetime64[ns]")
    assert core_dates._infer_frequency_alias(duplicate) is None
    fortnightly = np.array(["2024-01-01", "2024-01-15", "2024-01-29"], dtype="datetime64[D]")
    assert core_dates.infer_annualization(fortnightly) == 26
