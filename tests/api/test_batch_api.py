"""Batch API tests: struct-of-arrays output and strict validation."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

import metriq as mq

pytestmark = pytest.mark.unit

PRICES = np.array([100.0, 101.0, 99.0, 103.0, 102.0, 105.0, 104.0, 108.0])
RETURNS = np.array([-0.02, 0.01, 0.03, -0.01, 0.02, -0.03, 0.04])


def make_dates(n_obs: int) -> np.ndarray:
    """Return consecutive calendar dates as ``datetime64[ns]``."""
    start = np.datetime64("2024-01-01", "D")
    return (start + np.arange(n_obs)).astype("datetime64[ns]")


FIELDS = (
    "total_return",
    "cagr",
    "mean",
    "volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "best",
    "worst",
    "win_rate",
    "profit_factor",
    "skew",
    "kurtosis",
)


def _assert_rows_match_prepared(
    matrix: np.ndarray,
    dates: np.ndarray,
    *,
    kind: str,
    **batch_options: Any,
) -> mq.BatchMetrics:
    """Compare every batch field with the matching prepared series metric."""
    result = mq.batch(matrix, dates, kind=kind, **batch_options)
    for row in range(matrix.shape[0]):
        prepared = mq.metrics(
            matrix[row],
            dates=dates,
            kind=kind,
            annualization=batch_options.get("annualization", 252.0),
            rf=batch_options.get("rf", 0.0),
        )
        expected = {
            "total_return": prepared.total_return(),
            "cagr": prepared.cagr(basis=batch_options.get("cagr_basis", "calendar")),
            "mean": prepared.mean(),
            "volatility": prepared.volatility(),
            "sharpe": prepared.sharpe(),
            "sortino": prepared.sortino(),
            "max_drawdown": prepared.max_drawdown(
                baseline=batch_options.get("drawdown_baseline", "running_max")
            ),
            "calmar": prepared.calmar(cagr_basis=batch_options.get("cagr_basis", "calendar")),
            "best": prepared.best(),
            "worst": prepared.worst(),
            "win_rate": prepared.win_rate(),
            "profit_factor": prepared.profit_factor(),
            "skew": prepared.skew(),
            "kurtosis": prepared.kurtosis(),
        }
        for field in FIELDS:
            np.testing.assert_allclose(
                getattr(result, field)[row],
                expected[field],
                err_msg=f"{field} row {row}",
                equal_nan=True,
            )
    return result


def test_batch_prices_matches_prepared_metrics() -> None:
    """Batch price rows match single-series prepared metrics."""
    dates = make_dates(PRICES.size)
    matrix = np.vstack((PRICES, PRICES * 1.01))
    result = _assert_rows_match_prepared(matrix, dates, kind="prices")
    assert result.kind == "prices"
    assert result.annualization == 252.0


def test_batch_returns_matches_prepared_metrics() -> None:
    """Batch return rows match single-series prepared metrics."""
    dates = make_dates(RETURNS.size)
    matrix = np.vstack((RETURNS, RETURNS * 0.5))
    result = _assert_rows_match_prepared(matrix, dates, kind="returns")
    assert result.kind == "returns"


def test_batch_auto_kind_detection() -> None:
    """Auto kind detects returns when any observed value is non-positive."""
    prices_dates = make_dates(PRICES.size)
    prices_result = mq.batch(np.vstack((PRICES, PRICES * 1.01)), prices_dates)
    assert prices_result.kind == "prices"
    returns_dates = make_dates(RETURNS.size)
    returns_result = mq.batch(np.vstack((RETURNS, RETURNS * 0.5)), returns_dates)
    assert returns_result.kind == "returns"


def test_batch_options_match_prepared() -> None:
    """Annualization, risk-free rate, basis, and drawdown policy are forwarded."""
    dates = make_dates(PRICES.size)
    matrix = np.vstack((PRICES, PRICES * 1.01))
    _assert_rows_match_prepared(
        matrix,
        dates,
        kind="prices",
        annualization=12.0,
        rf=0.02,
    )
    _assert_rows_match_prepared(
        matrix,
        dates,
        kind="prices",
        cagr_basis="periods",
        drawdown_baseline="explicit",
    )
    result = mq.batch(matrix, dates, kind="prices", annualize=False)
    prepared = mq.metrics(matrix[0], dates=dates, kind="prices")
    assert result.volatility[0] == pytest.approx(prepared.volatility(annualize=False))


def test_batch_rejects_non_positive_explicit_prices() -> None:
    """Explicit prices must be strictly positive."""
    dates = make_dates(3)
    with pytest.raises(ValueError, match="prices must be strictly positive"):
        mq.batch(np.array([[1.0, 0.0, 2.0]]), dates, kind="prices")


def test_batch_rejects_series_rf() -> None:
    """The batch kernel only supports a scalar risk-free rate."""
    dates = make_dates(PRICES.size)
    with pytest.raises(TypeError, match="batch rf must be a scalar"):
        mq.batch(PRICES.reshape(1, -1), dates, kind="prices", rf=cast("float", [0.01]))


def test_batch_rejects_non_numeric_scalars() -> None:
    """Batch rf/annualization reject bool and string scalars."""
    dates = make_dates(PRICES.size)
    truthy = True
    with pytest.raises(TypeError, match="batch rf must be a scalar"):
        mq.batch(PRICES.reshape(1, -1), dates, rf=cast("float", truthy))
    with pytest.raises(TypeError, match="annualization must be a numeric scalar"):
        mq.batch(PRICES.reshape(1, -1), dates, annualization=cast("float", "252"))


def test_batch_rejects_invalid_matrix_and_dates() -> None:
    """Shapes, missing rows, and date lengths are validated strictly."""
    dates = make_dates(3)
    with pytest.raises(ValueError, match="must be 2D"):
        mq.batch(np.array([1.0, 2.0, 3.0]), dates)
    with pytest.raises(ValueError, match="entirely NaN row"):
        mq.batch(np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]]), dates)
    with pytest.raises(ValueError, match="does not match"):
        mq.batch(np.array([[1.0, 2.0, 3.0]]), make_dates(2))
