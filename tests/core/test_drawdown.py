"""Drawdown series, episode, and summary tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from metriq.core.drawdown import (
    BaselinePolicy,
    EpisodePolicy,
    avg_drawdown,
    avg_drawdown_days,
    drawdown_episodes,
    drawdown_result,
    drawdown_series,
    max_drawdown,
    max_drawdown_rows,
)

pytestmark = pytest.mark.unit


def test_running_max_drawdown_series() -> None:
    """The running-max series compares prices with the running observed maximum."""
    prices = np.array([100.0, 120.0, 90.0, 100.0, 130.0])
    result = drawdown_series(prices)
    assert result == pytest.approx([0.0, 0.0, -0.25, 100.0 / 120.0 - 1.0, 0.0])
    assert drawdown_series([]).size == 0


def test_running_max_drawdown_series_forward_fills_gaps() -> None:
    """Interior missing prices carry the previous level; leading gaps stay missing."""
    result = drawdown_series([np.nan, 100.0, np.nan, 90.0])
    assert np.isnan(result[0])
    assert result[1:] == pytest.approx([0.0, 0.0, -0.1])


def test_explicit_drawdown_series_uses_first_price_as_baseline() -> None:
    """A price series starts at its first print, without inventing a higher peak."""
    prices = np.array([90.0, 95.0, 100.0])
    result = drawdown_series(prices, baseline="explicit")
    assert result == pytest.approx([0.0, 0.0, 0.0])


def test_explicit_drawdown_series_uses_known_return_baseline() -> None:
    """Rebuilt return prices are compared with their known 1.0 starting equity."""
    result = drawdown_series([0.9, 0.95, 1.0], baseline="explicit", from_returns=True)
    assert result == pytest.approx([-0.1, -0.05, 0.0])
    backfilled = drawdown_series([np.nan, 100.0, 90.0], baseline="explicit")
    assert backfilled[0] == 0.0
    assert backfilled[2] == pytest.approx(-0.1)


def test_explicit_drawdown_series_cleans_signed_zero() -> None:
    """Signed zero and non-finite ratio artifacts are normalized to zero."""
    result = drawdown_series([1.0, 1.0, 2.0], baseline="explicit")
    assert not np.signbit(result).any()


def test_drawdown_series_rejects_invalid_baseline() -> None:
    """Baseline policies are explicit and validated."""
    with pytest.raises(ValueError, match="baseline must be"):
        drawdown_series([100.0], baseline=cast("BaselinePolicy", "other"))


@pytest.mark.parametrize("baseline", ["running_max", "explicit"])
@pytest.mark.parametrize("from_returns", [False, True])
def test_max_drawdown_rows_matches_scalar_rows(baseline: str, from_returns: bool) -> None:
    """Row-wise drawdowns match per-row calls for gaps and clean matrices."""
    policy = cast("BaselinePolicy", baseline)
    rng = np.random.default_rng(7)
    gapped = rng.normal(100.0, 1.0, (5, 40))
    gapped[0, :5] = np.nan
    gapped[1, 10:15] = np.nan
    gapped[2, -3:] = np.nan
    gapped[3] = 100.0
    clean = rng.normal(100.0, 1.0, (3, 25))
    for prices in (gapped, clean):
        result = max_drawdown_rows(prices, baseline=policy, from_returns=from_returns)
        expected = [max_drawdown(row, baseline=policy, from_returns=from_returns) for row in prices]
        np.testing.assert_allclose(result, expected, equal_nan=True)


EPISODE_DATES = np.array(
    [
        "2024-01-01",
        "2024-01-02",
        "2024-01-05",
        "2024-01-06",
        "2024-01-07",
        "2024-01-10",
        "2024-01-11",
        "2024-01-12",
    ],
    dtype="datetime64[D]",
)
EPISODE_DD = np.array([0.0, -0.1, 0.0, 0.0, -0.2, -0.05, 0.0, 0.0])


def test_recovery_episodes_span_calendar_days() -> None:
    """Recovery episodes end at the recovery observation and span calendar days."""
    episodes = drawdown_episodes(EPISODE_DD, EPISODE_DATES, policy="recovery")
    assert len(episodes) == 2
    assert episodes.start_indices.tolist() == [1, 4]
    assert episodes.end_indices.tolist() == [2, 6]
    assert episodes.valley_indices.tolist() == [1, 4]
    assert episodes.length_days.tolist() == [3, 4]
    assert episodes.depth == pytest.approx([-0.1, -0.2])
    np.testing.assert_array_equal(
        episodes.start_dates,
        np.array(["2024-01-02", "2024-01-07"], dtype="datetime64[ns]"),
    )


def test_underwater_episodes_count_inclusively() -> None:
    """Underwater episodes end on the last underwater observation."""
    episodes = drawdown_episodes(EPISODE_DD, EPISODE_DATES, policy="underwater")
    assert episodes.end_indices.tolist() == [1, 5]
    assert episodes.length_days.tolist() == [1, 4]
    np.testing.assert_array_equal(
        episodes.end_dates,
        np.array(["2024-01-02", "2024-01-10"], dtype="datetime64[ns]"),
    )


def test_episodes_start_underwater() -> None:
    """A series that begins underwater opens an episode at its first point."""
    dd = np.array([-0.1, -0.05, 0.0])
    dates = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[D]")
    episodes = drawdown_episodes(dd, dates)
    assert episodes.start_indices.tolist() == [0]
    assert episodes.valley_indices.tolist() == [0]
    assert episodes.end_indices.tolist() == [2]
    assert episodes.length_days.tolist() == [2]


def test_episodes_end_underwater() -> None:
    """A series that never recovers ends at its final observation."""
    dd = np.array([0.0, -0.1, -0.05])
    dates = np.array(["2024-01-01", "2024-01-02", "2024-01-05"], dtype="datetime64[D]")
    episodes = drawdown_episodes(dd, dates)
    assert episodes.end_indices.tolist() == [2]
    assert episodes.length_days.tolist() == [3]


def test_episodes_trim_leading_missing_and_skip_no_drawdown() -> None:
    """Leading gaps are trimmed; a flat series has no episodes."""
    dd = np.array([np.nan, np.nan, -0.1, 0.0])
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    episodes = drawdown_episodes(dd, dates)
    assert episodes.start_indices.tolist() == [2]
    flat = drawdown_episodes(np.zeros(3), dates[:3], include_clean_depth=True)
    assert len(flat) == 0
    assert flat.clean_depth is not None
    assert flat.clean_depth.size == 0
    all_missing = drawdown_episodes(np.full(3, np.nan), dates[:3], include_clean_depth=True)
    assert len(all_missing) == 0
    assert all_missing.clean_depth is not None
    empty = drawdown_episodes([], [], policy="recovery")
    assert len(empty) == 0
    assert empty.clean_depth is None


def test_episodes_clean_depth() -> None:
    """The 99% clean depth excludes the deepest one-percent tail."""
    dd = np.array([0.0, -0.1, -0.2, -0.3, 0.0])
    dates = np.datetime64("2024-01-01", "D") + np.arange(5).astype("timedelta64[D]")
    episodes = drawdown_episodes(dd, dates, policy="underwater", include_clean_depth=True)
    assert episodes.depth.tolist() == pytest.approx([-0.3])
    assert episodes.clean_depth is not None
    assert episodes.clean_depth.tolist() == pytest.approx([-0.2])


def test_episode_minimum_handles_all_missing_window() -> None:
    """An interior all-missing underwater run yields a NaN depth."""
    dd = np.array([0.0, np.nan])
    dates = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    episodes = drawdown_episodes(dd, dates)
    assert episodes.depth.size == 1
    assert np.isnan(episodes.depth[0])
    assert episodes.start_indices.tolist() == [1]
    with_clean = drawdown_episodes(dd, dates, include_clean_depth=True)
    assert with_clean.clean_depth is not None
    assert np.isnan(with_clean.clean_depth[0])


def test_episodes_reject_invalid_policy_and_length() -> None:
    """Episode policies and date alignment are validated."""
    with pytest.raises(ValueError, match="policy must be"):
        drawdown_episodes(
            [0.0], [np.datetime64("2024-01-01")], policy=cast("EpisodePolicy", "other")
        )
    with pytest.raises(ValueError, match="does not match"):
        drawdown_episodes([0.0, -0.1], [np.datetime64("2024-01-01")])


def test_drawdown_result_and_summaries() -> None:
    """The combined result and average summaries agree with the components."""
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    prices = np.array([100.0, 80.0, 120.0, 90.0])
    result = drawdown_result(prices, dates, baseline="running_max", episode_policy="underwater")
    assert result.dates is not None
    assert result.series.min() == pytest.approx(-0.25)
    assert len(result.episodes) == 2
    assert max_drawdown(prices) == pytest.approx(-0.25)
    assert avg_drawdown(result.episodes) == pytest.approx(-0.225)
    assert avg_drawdown_days(result.episodes) == pytest.approx(1.0)
    empty = drawdown_episodes([0.0], dates[:1])
    assert np.isnan(avg_drawdown(empty))
    assert np.isnan(avg_drawdown_days(empty))
    assert np.isnan(max_drawdown([]))
