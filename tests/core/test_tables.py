"""Monthly, distribution, and comparison payload tests."""

from __future__ import annotations

import numpy as np
import pytest

from metriq.core.tables import (
    MonthlyReturnsTable,
    compare_table,
    distribution_summary,
    monthly_returns_table,
)

pytestmark = pytest.mark.unit

MONTH_DATES = np.array(
    ["2023-01-31", "2023-02-28", "2023-12-31", "2024-01-31"],
    dtype="datetime64[D]",
)
MONTH_RETURNS = np.array([0.01, 0.02, 0.03, 0.04])

COMPARE_DATES = np.array(
    ["2024-01-05", "2024-01-19", "2024-02-02"],
    dtype="datetime64[D]",
)
COMPARE_RETURNS = np.array([0.01, -0.02, 0.03])
COMPARE_BENCHMARK = np.array([0.005, -0.01, 0.02])


def test_monthly_returns_table_shape_and_zeros() -> None:
    """Unobserved months are zero and EOY is a thirteenth column."""
    table = monthly_returns_table(MONTH_RETURNS, MONTH_DATES)
    assert isinstance(table, MonthlyReturnsTable)
    assert table.months == (
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
        "EOY",
    )
    assert table.years == (2023, 2024)
    assert table.values.shape == (2, 13)
    np.testing.assert_allclose(table.values[0, :3], [0.01, 0.02, 0.0])
    assert table.values[0, 3:11].sum() == 0.0
    assert table.values[0, 11] == pytest.approx(0.03)
    assert table.values[0, 12] == pytest.approx((1.01 * 1.02 * 1.03) - 1.0)
    assert table.values[1, 0] == pytest.approx(0.04)
    assert table.values[1, 12] == pytest.approx(0.04)


def test_monthly_returns_table_without_eoy_and_uncompounded() -> None:
    """The table can omit EOY and aggregate by summing."""
    table = monthly_returns_table(MONTH_RETURNS, MONTH_DATES, eoy=False)
    assert table.months == (
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    )
    assert table.values.shape == (2, 12)
    summed = monthly_returns_table(
        MONTH_RETURNS,
        MONTH_DATES,
        compounded=False,
    )
    assert summed.values[0, 12] == pytest.approx(0.06)


def test_distribution_summary_reports_each_period_and_outliers() -> None:
    """Distribution keys cover daily through yearly numeric statistics."""
    summary = distribution_summary(MONTH_RETURNS, MONTH_DATES, compounded=False)
    for period in ("Daily", "Weekly", "Monthly", "Quarterly", "Yearly"):
        assert f"{period}_count" in summary
        assert f"{period}_median" in summary
        assert f"{period}_outlier_count" in summary
    assert summary["Daily_count"] == 4
    assert summary["Daily_mean"] == pytest.approx(0.025)
    assert summary["Daily_median"] == pytest.approx(0.025)
    assert summary["Monthly_count"] == 4
    assert summary["Quarterly_count"] == 3
    assert summary["Yearly_count"] == 2
    assert all(isinstance(value, float) for value in summary.values())


def test_distribution_summary_marks_iqr_outliers() -> None:
    """The 1.5 IQR rule identifies a single extreme daily observation."""
    dates = np.array(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
        dtype="datetime64[D]",
    )
    returns = np.array([0.01, 0.011, 0.009, 0.01, 0.5])
    summary = distribution_summary(returns, dates)
    assert summary["Daily_outlier_count"] == 1.0
    assert summary["Daily_outlier_max"] == pytest.approx(0.5)
    assert summary["Daily_mean"] == pytest.approx(float(np.mean(returns)))


def test_distribution_summary_without_dates_only_reports_daily() -> None:
    """Calendar periods require dates; Daily always works."""
    summary = distribution_summary(MONTH_RETURNS)
    assert summary["Daily_count"] == 4
    assert "Weekly_count" not in summary
    assert "Yearly_count" not in summary


def test_compare_table_raw_rows_are_percentages() -> None:
    """Raw comparisons use percentage scaling."""
    labels, strategy, benchmark = compare_table(COMPARE_RETURNS, COMPARE_BENCHMARK)
    assert labels == ["0", "1", "2"]
    np.testing.assert_allclose(strategy, COMPARE_RETURNS * 100.0)
    np.testing.assert_allclose(benchmark, COMPARE_BENCHMARK * 100.0)
    dated_labels, _, _ = compare_table(
        COMPARE_RETURNS,
        COMPARE_BENCHMARK,
        dates=COMPARE_DATES,
    )
    assert dated_labels == ["2024-01-05", "2024-01-19", "2024-02-02"]


def test_compare_table_monthly_components() -> None:
    """Monthly aggregation groups by month-of-year and compounds."""
    labels, strategy, benchmark = compare_table(
        COMPARE_RETURNS,
        COMPARE_BENCHMARK,
        aggregate="M",
        dates=COMPARE_DATES,
    )
    assert labels == ["1", "2"]
    np.testing.assert_allclose(strategy, [(1.01 * 0.98 - 1.0) * 100.0, 3.0])
    np.testing.assert_allclose(benchmark, [(1.005 * 0.99 - 1.0) * 100.0, 2.0])


def test_compare_table_quarterly_and_rounding() -> None:
    """Quarterly aggregation and optional rounding are supported."""
    labels, strategy, benchmark = compare_table(
        COMPARE_RETURNS,
        COMPARE_BENCHMARK,
        aggregate="quarter",
        dates=COMPARE_DATES,
        round_vals=2,
    )
    assert labels == ["1"]
    np.testing.assert_allclose(strategy, [round((1.01 * 0.98 * 1.03 - 1.0) * 100.0, 2)])
    np.testing.assert_allclose(
        benchmark,
        [round((1.005 * 0.99 * 1.02 - 1.0) * 100.0, 2)],
    )


def test_compare_table_validation() -> None:
    """Mismatched lengths and calendar aggregation without dates fail."""
    with pytest.raises(ValueError, match="same length"):
        compare_table(COMPARE_RETURNS, COMPARE_BENCHMARK[:-1])
    with pytest.raises(ValueError, match="dates are required"):
        compare_table(COMPARE_RETURNS, COMPARE_BENCHMARK, aggregate="M")
    with pytest.raises(ValueError, match="unsupported aggregate"):
        compare_table(
            COMPARE_RETURNS,
            COMPARE_BENCHMARK,
            aggregate="fortnight",
            dates=COMPARE_DATES,
        )
