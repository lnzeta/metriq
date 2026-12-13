"""Period aggregation, return tables, and lookback tests."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from metriq.core.periods import (
    LookbackMode,
    NanPolicy,
    PeriodToDateFallback,
    ResampledSeries,
    group_bounds,
    grouped_returns,
    last_observation,
    lookback_return,
    lookback_returns,
    monthly_price_endpoints,
    monthly_returns,
    period_price_endpoints,
    period_to_date_return,
    resampled_last,
    return_table,
    return_table_from_monthly_returns,
    rolling_12m_returns,
    rolling_period_returns,
    rolling_resampled_returns,
    yearly_price_endpoints,
    yearly_returns,
)

pytestmark = pytest.mark.unit

DATES = np.array(["2024-01-02", "2024-01-31", "2024-02-01", "2024-02-29"], dtype="datetime64[D]")
RETURNS = np.array([0.10, -0.05, 0.02, 0.03])


def test_group_bounds() -> None:
    """Group boundaries are inclusive and match consecutive code runs."""
    starts, ends = group_bounds(np.array([1, 1, 2, 2, 2, 3]))
    assert starts.tolist() == [0, 2, 5]
    assert ends.tolist() == [1, 4, 5]
    empty_starts, empty_ends = group_bounds(np.array([], dtype=np.int64))
    assert empty_starts.size == 0
    assert empty_ends.size == 0


def test_last_observation() -> None:
    """The last value and date of each period are selected."""
    values = np.array([1.0, 2.0, 3.0, 4.0])
    result = last_observation(values, DATES, "month")
    assert result.values.tolist() == [2.0, 4.0]
    np.testing.assert_array_equal(
        result.dates,
        np.array(["2024-01-31", "2024-02-29"], dtype="datetime64[ns]"),
    )
    assert period_price_endpoints(values, DATES, "month").values.tolist() == [2.0, 4.0]
    assert monthly_price_endpoints(values, DATES).values.tolist() == [2.0, 4.0]
    yearly_dates = np.array(["2023-12-29", "2024-01-02"], dtype="datetime64[D]")
    assert yearly_price_endpoints([1.0, 2.0], yearly_dates).values.tolist() == [1.0, 2.0]
    empty = last_observation([], [], "month")
    assert empty.values.size == 0
    assert empty.dates.size == 0


def test_grouped_returns_compounded_and_summed() -> None:
    """Period returns compound or sum within each group."""
    monthly = monthly_returns(RETURNS, DATES)
    assert monthly.values == pytest.approx([1.10 * 0.95 - 1.0, 1.02 * 1.03 - 1.0])
    summed = monthly_returns(RETURNS, DATES, compounded=False)
    assert summed.values == pytest.approx([0.05, 0.05])
    assert monthly.dates.size == 2


def test_grouped_returns_yearly() -> None:
    """Yearly aggregation uses calendar years."""
    dates = np.array(["2023-12-31", "2024-01-02", "2024-12-31"], dtype="datetime64[D]")
    returns = np.array([0.10, 0.05, -0.05])
    result = yearly_returns(returns, dates)
    assert result.values == pytest.approx([0.10, 1.05 * 0.95 - 1.0])


def test_grouped_returns_weekly() -> None:
    """Weekly aggregation groups Monday-to-Sunday observations."""
    dates = np.array(["2024-01-01", "2024-01-05", "2024-01-08"], dtype="datetime64[D]")
    returns = np.array([0.10, 0.20, 0.30])
    result = grouped_returns(returns, dates, "week")
    assert result.values == pytest.approx([1.10 * 1.20 - 1.0, 0.30])
    np.testing.assert_array_equal(
        result.dates,
        np.array(["2024-01-05", "2024-01-08"], dtype="datetime64[ns]"),
    )


def test_grouped_returns_nan_policies() -> None:
    """Missing returns are skipped or propagated explicitly."""
    returns = np.array([0.10, np.nan, 0.02, 0.03])
    skipped = monthly_returns(returns, DATES)
    assert skipped.values == pytest.approx([0.10, 1.02 * 1.03 - 1.0])
    propagated = monthly_returns(returns, DATES, nan_policy="propagate")
    assert np.isnan(propagated.values[0])
    propagated_sum = monthly_returns(returns, DATES, compounded=False, nan_policy="propagate")
    assert np.isnan(propagated_sum.values[0])
    with pytest.raises(ValueError, match="nan_policy must be"):
        grouped_returns(returns, DATES, nan_policy=cast("NanPolicy", "other"))


def test_grouped_returns_all_nan_period_is_nan() -> None:
    """A period with no observed returns is NaN, not a phantom 0.0.

    Regression: the skip aggregate filled NaN growth with 1.0 / sums with
    0.0, so an all-NaN month looked flat and won ``best`` at 0.0.
    """
    dates = np.array(
        ["2024-01-05", "2024-02-02", "2024-02-20", "2024-03-04"], dtype="datetime64[ns]"
    )
    returns = np.array([-0.05, np.nan, np.nan, -0.01])
    result = grouped_returns(returns, dates, "month")
    assert result.values[0] == pytest.approx(-0.05)
    assert np.isnan(result.values[1])
    assert result.values[2] == pytest.approx(-0.01)
    summed = grouped_returns(returns, dates, "month", compounded=False)
    assert np.isnan(summed.values[1])


def test_grouped_returns_drop_first() -> None:
    """The first partial period can be dropped."""
    result = monthly_returns(RETURNS, DATES, drop_first=True)
    assert np.isnan(result.values[0])
    assert result.values[1] == pytest.approx(1.02 * 1.03 - 1.0)
    yearly = yearly_returns(RETURNS, DATES, drop_first=True)
    assert np.isnan(yearly.values[0])


def test_grouped_returns_empty() -> None:
    """Empty returns produce empty period series."""
    result = grouped_returns([], [], "month")
    assert result.values.size == 0
    assert result.codes.size == 0


def test_return_table() -> None:
    """The return table fills missing months with zero and compounds YTD."""
    dates = np.array(
        ["2023-12-29", "2024-01-31", "2024-02-29", "2024-12-31"], dtype="datetime64[D]"
    )
    returns = np.array([0.10, 0.05, -0.02, 0.03])
    table = return_table(returns, dates)
    assert table.years.tolist() == [2023, 2024]
    assert table.months.shape == (2, 12)
    assert table.months[0, 11] == pytest.approx(0.10)
    assert table.months[1, 0] == pytest.approx(0.05)
    assert table.months[1, 1] == pytest.approx(-0.02)
    assert table.months[1, 11] == pytest.approx(0.03)
    assert table.ytd.tolist() == pytest.approx([0.10, 1.05 * 0.98 * 1.03 - 1.0])
    summed = return_table(returns, dates, compounded=False)
    assert summed.ytd.tolist() == pytest.approx([0.10, 0.05 - 0.02 + 0.03])
    empty = return_table([], [])
    assert empty.years.size == 0
    assert empty.months.shape == (0, 12)


PRICE_DATES = np.array(
    ["2023-01-31", "2023-02-28", "2023-03-31", "2023-04-28", "2023-05-15"],
    dtype="datetime64[D]",
)
PRICES = np.array([100.0, 110.0, 120.0, 130.0, 140.0])


def test_lookback_returns_calendar_month_end() -> None:
    """A month-end final observation anchors on the same month code months back."""
    result = lookback_returns(PRICES[:4], PRICE_DATES[:4], months=(1, 3), mode="calendar")
    assert result.labels == ("1m", "3m")
    assert result.values == pytest.approx([130.0 / 120.0 - 1.0, 130.0 / 100.0 - 1.0])


def test_lookback_returns_calendar_mid_month() -> None:
    """A mid-month final observation anchors on the same day months back."""
    result = lookback_returns(PRICES, PRICE_DATES, months=(1, 3, 12), mode="calendar")
    assert result.values[0] == pytest.approx(140.0 / 120.0 - 1.0)
    assert result.values[1] == pytest.approx(140.0 / 100.0 - 1.0)
    assert np.isnan(result.values[2])


def test_lookback_returns_weekend_month_end() -> None:
    """Saturday and Sunday month ends roll back to the last business day."""
    saturday_dates = np.array(["2023-07-31", "2023-08-31", "2023-09-30"], dtype="datetime64[D]")
    saturday_prices = np.array([100.0, 110.0, 121.0])
    assert lookback_returns(saturday_prices, saturday_dates, months=(1,), mode="calendar").values[
        0
    ] == pytest.approx(121.0 / 110.0 - 1.0)
    sunday_dates = np.array(["2023-02-28", "2023-03-31", "2023-04-30"], dtype="datetime64[D]")
    sunday_prices = np.array([100.0, 110.0, 121.0])
    assert lookback_returns(sunday_prices, sunday_dates, months=(1,), mode="calendar").values[
        0
    ] == pytest.approx(121.0 / 110.0 - 1.0)
    weekday_dates = np.array(["2023-03-31", "2023-04-28", "2023-05-31"], dtype="datetime64[D]")
    weekday_prices = np.array([100.0, 110.0, 121.0])
    assert lookback_returns(weekday_prices, weekday_dates, months=(1,), mode="calendar").values[
        0
    ] == pytest.approx(121.0 / 110.0 - 1.0)


def test_lookback_returns_row_mode() -> None:
    """Row-count mode counts observations back from the last observed value."""
    daily_dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        dtype="datetime64[D]",
    )
    daily_prices = np.array([100.0, 101.0, 102.0, 103.0, 105.0])
    result = lookback_returns(
        daily_prices,
        daily_dates,
        months=(1,),
        mode="rows",
        annualization=12,
    )
    assert result.values[0] == pytest.approx(105.0 / 103.0 - 1.0)
    long_result = lookback_returns(
        daily_prices, daily_dates, months=(12,), mode="rows", annualization=12
    )
    assert np.isnan(long_result.values[0])


def test_lookback_returns_nan_and_validation() -> None:
    """All-missing prices yield NaN and invalid options raise."""
    result = lookback_returns(
        [np.nan, np.nan],
        np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"),
        months=(1,),
    )
    assert np.isnan(result.values[0])
    with pytest.raises(ValueError, match="mode must be"):
        lookback_returns(PRICES, PRICE_DATES, mode=cast("LookbackMode", "other"))
    with pytest.raises(ValueError, match="positive integers"):
        lookback_returns(PRICES, PRICE_DATES, months=())
    with pytest.raises(ValueError, match="positive integers"):
        lookback_returns(PRICES, PRICE_DATES, months=(0,))


def test_period_to_date_return() -> None:
    """MTD and YTD use the immediately preceding period's last observation."""
    dates = np.array(
        ["2022-12-30", "2023-01-31", "2023-05-15", "2023-12-29"], dtype="datetime64[D]"
    )
    prices = np.array([100.0, 105.0, 110.0, 120.0])
    assert np.isnan(period_to_date_return(prices, dates, "month"))
    assert period_to_date_return(prices, dates, "year") == pytest.approx(120.0 / 100.0 - 1.0)
    assert np.isnan(period_to_date_return([np.nan, np.nan], dates[:2], "month"))
    assert period_to_date_return(prices[:1], dates[:1], "month") == 0.0
    assert np.isnan(period_to_date_return(prices[:1], dates[:1], "month", fallback="nan"))
    trailing = np.array([100.0, 105.0, 110.0, np.nan])
    assert np.isnan(period_to_date_return(trailing, dates, "month"))


def test_period_to_date_return_falls_back_to_current_period() -> None:
    """A missing prior period uses the current period's first observation."""
    dates = np.array(
        ["2024-01-02", "2024-01-03", "2024-02-01", "2024-02-02"], dtype="datetime64[D]"
    )
    prices = np.array([100.0, 101.0, 102.0, 105.0])
    assert period_to_date_return(prices, dates, "month") == pytest.approx(105.0 / 101.0 - 1.0)
    gapped = np.array(["2024-01-02", "2024-03-01", "2024-03-04"], dtype="datetime64[D]")
    assert period_to_date_return([100.0, 110.0, 115.0], gapped, "month") == pytest.approx(
        115.0 / 110.0 - 1.0
    )
    single_month = np.array(["2024-02-01", "2024-02-02"], dtype="datetime64[D]")
    assert period_to_date_return([100.0, 110.0], single_month, "month") == pytest.approx(0.1)
    assert np.isnan(period_to_date_return([100.0, 110.0], single_month, "month", fallback="nan"))
    with pytest.raises(ValueError, match="fallback must be"):
        period_to_date_return(
            prices, dates, "month", fallback=cast("PeriodToDateFallback", "other")
        )


def test_rolling_period_returns() -> None:
    """Rolling returns are price ratios over a fixed number of period ends."""
    dates = np.array(
        ["2023-01-31", "2023-02-28", "2023-03-31", "2023-04-28"], dtype="datetime64[D]"
    )
    prices = np.array([100.0, 110.0, 121.0, 130.0])
    result = rolling_period_returns(prices, dates, window=2)
    assert np.isnan(result.values[:2]).all()
    assert result.values[2] == pytest.approx(121.0 / 100.0 - 1.0)
    assert result.values[3] == pytest.approx(130.0 / 110.0 - 1.0)
    short = rolling_period_returns(prices[:2], dates[:2], window=2)
    assert np.isnan(short.values).all()
    with pytest.raises(ValueError, match="window must be positive"):
        rolling_period_returns(prices, dates, window=0)


def test_rolling_12m_returns() -> None:
    """The twelve-month helper uses monthly endpoints and a 12-period window."""
    dates = np.arange("2022-01", "2023-03", dtype="datetime64[M]").astype("datetime64[ns]")
    prices = 100.0 + np.arange(14, dtype=np.float64)
    result = rolling_12m_returns(prices, dates)
    assert np.isnan(result.values[:12]).all()
    assert result.values[12] == pytest.approx((112.0 / 100.0) - 1.0)


def test_resampled_last_day_month_year() -> None:
    """Resampling keeps empty periods and uses period-end labels."""
    dates = np.array(["2024-01-02", "2024-01-04", "2024-02-29"], dtype="datetime64[D]")
    values = np.array([1.0, 3.0, 4.0])
    daily = resampled_last(values, dates, "day")
    assert isinstance(daily, ResampledSeries)
    assert daily.freq == "day"
    assert daily.labels[0] == np.datetime64("2024-01-02")
    assert daily.labels[-1] == np.datetime64("2024-02-29")
    assert daily.labels.size == 59
    assert daily.data[0] == pytest.approx(1.0)
    assert np.isnan(daily.data[1])
    assert daily.data[2] == pytest.approx(3.0)
    monthly = resampled_last(values, dates, "month")
    assert monthly.data.tolist() == pytest.approx([3.0, 4.0], nan_ok=True)
    np.testing.assert_array_equal(
        monthly.labels, np.array(["2024-01-31", "2024-02-29"], dtype="datetime64[ns]")
    )
    yearly = resampled_last(values, dates, "year")
    assert yearly.data.tolist() == pytest.approx([4.0])
    np.testing.assert_array_equal(yearly.labels, np.array(["2024-12-31"], dtype="datetime64[ns]"))
    empty = resampled_last([], [], "day")
    assert empty.data.size == 0
    assert empty.labels.size == 0
    with pytest.raises(ValueError, match="freq must be"):
        resampled_last(values, dates, cast("Any", "quarter"))


def test_return_table_from_monthly_returns() -> None:
    """Monthly assembly ignores missing values and compounds the YTD row."""
    dates = np.array(["2024-01-31", "2024-02-29", "2024-03-31"], dtype="datetime64[D]")
    returns = np.array([0.1, np.nan, -0.05])
    table = return_table_from_monthly_returns(returns, dates)
    assert table.years.tolist() == [2024]
    assert table.months[0, 0] == pytest.approx(0.1)
    assert table.months[0, 1] == 0.0
    assert table.months[0, 2] == pytest.approx(-0.05)
    assert table.ytd[0] == pytest.approx(1.1 * 0.95 - 1.0)
    summed = return_table_from_monthly_returns(returns, dates, compounded=False)
    assert summed.ytd[0] == pytest.approx(0.05)
    empty = return_table_from_monthly_returns([], [])
    assert empty.years.size == 0
    assert empty.months.shape == (0, 12)


def test_lookback_return_validation() -> None:
    """Single-lookback helper exposes the underlying validation."""
    assert lookback_return(PRICES, PRICE_DATES, 1) == pytest.approx(140.0 / 120.0 - 1.0)
    assert np.isnan(lookback_return(PRICES[:2], PRICE_DATES[:2], 12))
    with pytest.raises(ValueError, match="months"):
        lookback_return(PRICES, PRICE_DATES, 0)
    with pytest.raises(ValueError, match="mode"):
        lookback_return(PRICES, PRICE_DATES, 1, mode=cast("LookbackMode", "other"))


def test_rolling_resampled_returns() -> None:
    """Resampled rolling returns retain empty calendar bins."""
    dates = np.array(["2023-01-31", "2023-03-31", "2024-01-31"], dtype="datetime64[D]")
    prices = np.array([100.0, 110.0, 121.0])
    result = rolling_resampled_returns(prices, dates, window=12)
    assert result.dates.size == 13
    assert np.isnan(result.values[11])
    assert result.values[12] == pytest.approx(121.0 / 100.0 - 1.0)
    short = rolling_resampled_returns(prices, dates, window=20)
    assert np.isnan(short.values).all()
    with pytest.raises(ValueError, match="window"):
        rolling_resampled_returns(prices, dates, window=0)
