"""Batch API tests: struct-of-arrays output and row/single equivalence."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

import metriq.optional
from metriq.core import batch as batch_core
from metriq.core.batch import batch_metrics
from metriq.core.drawdown import BaselinePolicy, max_drawdown
from metriq.core.metrics import (
    CagrBasis,
    best,
    cagr,
    calmar,
    kurtosis,
    mean_return,
    profit_factor,
    sharpe,
    skew,
    sortino,
    total_return,
    volatility,
    win_rate,
    worst,
)
from metriq.core.returns import simple_returns

if TYPE_CHECKING:
    from metriq.core.types import Kind

pytestmark = pytest.mark.unit

_BATCH_FIELDS = (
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


def _dates(n_obs: int) -> np.ndarray:
    """Return business-day-like consecutive calendar dates."""
    start = np.datetime64("2020-01-01", "D")
    return (start + np.arange(n_obs)).astype("datetime64[ns]")


def _assert_matches_scalar(
    navs: np.ndarray,
    dates: np.ndarray,
    *,
    kind: Kind = "prices",
    annualization: float = 252.0,
    rf: float = 0.0,
    annualize: bool = True,
    cagr_basis: CagrBasis = "calendar",
    drawdown_baseline: BaselinePolicy = "running_max",
) -> None:
    """Compare every batch field with the corresponding scalar loop."""
    result = batch_metrics(
        navs,
        dates,
        kind=kind,
        annualization=annualization,
        rf=rf,
        annualize=annualize,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
    )
    for row in range(navs.shape[0]):
        series = navs[row]
        if kind == "prices":
            returns = simple_returns(series)
            prices = series
            from_returns = False
        else:
            returns = series
            prices = np.cumprod(np.where(np.isnan(series), 1.0, 1.0 + series))
            from_returns = True
        expected = {
            "total_return": total_return(series, kind=kind),
            "cagr": cagr(
                series,
                dates,
                kind=kind,
                basis=cagr_basis,
                annualization=annualization,
            ),
            "mean": mean_return(returns, annualization=annualization, annualize=annualize),
            "volatility": volatility(returns, annualization=annualization, annualize=annualize),
            "sharpe": sharpe(
                returns,
                rf,
                annualization=annualization,
                annualize=annualize,
            ),
            "sortino": sortino(
                returns,
                rf,
                annualization=annualization,
                annualize=annualize,
            ),
            "max_drawdown": max_drawdown(
                prices,
                baseline=drawdown_baseline,
                from_returns=from_returns,
            ),
            "calmar": calmar(
                series,
                dates,
                kind=kind,
                annualization=annualization,
                cagr_basis=cagr_basis,
                drawdown_baseline=drawdown_baseline,
            ),
            "best": best(returns),
            "worst": worst(returns),
            "win_rate": win_rate(returns),
            "profit_factor": profit_factor(returns),
            "skew": skew(returns),
            "kurtosis": kurtosis(returns),
        }
        for field, value in expected.items():
            np.testing.assert_allclose(
                getattr(result, field)[row],
                value,
                equal_nan=True,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"{field} row {row}",
            )


def test_batch_matches_scalar_prices() -> None:
    """Batch price metrics equal single-series calls, including gaps."""
    rng = np.random.default_rng(1)
    navs = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, (5, 300)), axis=1)
    navs[1, 40] = np.nan
    navs[2, 10:15] = np.nan
    navs[3, 0] = np.nan
    dates = _dates(300)
    _assert_matches_scalar(navs, dates)
    _assert_matches_scalar(navs, dates, cagr_basis="periods", drawdown_baseline="explicit")


def test_batch_numba_dispatch_matches_scalar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Threshold-forced fused-kernel dispatch matches scalar calls."""
    pytest.importorskip("numba")
    monkeypatch.setattr(batch_core, "_NUMBA_MIN_WORK", 0)
    monkeypatch.setattr(batch_core, "_NUMBA_COMPILED_MIN_WORK", 0)
    rng = np.random.default_rng(1)
    navs = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, (5, 300)), axis=1)
    navs[1, 40] = np.nan
    navs[3, 0] = np.nan
    _assert_matches_scalar(navs, _dates(300))
    assert "batch_row_stats" in batch_core._NUMBA_STATE.get("compiled", set())


def test_batch_matches_scalar_returns() -> None:
    """Batch return metrics equal single-series calls, including gaps."""
    rng = np.random.default_rng(2)
    returns = rng.normal(0.0002, 0.01, (4, 250))
    returns[0, 30] = np.nan
    returns[1, 0] = np.nan
    dates = _dates(250)
    _assert_matches_scalar(returns, dates, kind="returns")
    _assert_matches_scalar(
        returns,
        dates,
        kind="returns",
        rf=0.04,
        annualize=False,
        cagr_basis="periods",
        drawdown_baseline="explicit",
    )


def test_batch_calendar_cagr_uses_intraday_time() -> None:
    """Calendar CAGR uses elapsed seconds, matching the scalar helper."""
    dates = np.array(
        ["2020-01-01T00:00", "2020-01-01T12:00", "2020-01-02T00:00"],
        dtype="datetime64[ns]",
    )
    navs = np.array([[100.0, 101.0, 102.0], [100.0, 99.0, 103.0]])
    result = batch_metrics(navs, dates)
    for row in range(navs.shape[0]):
        expected = cagr(navs[row], dates)
        np.testing.assert_allclose(result.cagr[row], expected, rtol=1e-12)


def test_batch_single_observation_prices() -> None:
    """A one-observation price row yields undefined return metrics."""
    result = batch_metrics([[100.0], [110.0]], _dates(1))
    assert np.isnan(result.total_return).all()
    assert np.isnan(result.volatility).all()
    assert np.isnan(result.sharpe).all()
    assert np.isnan(result.sortino).all()
    assert np.isnan(result.cagr).all()
    assert np.isnan(result.win_rate).all()
    assert result.max_drawdown.tolist() == [0.0, 0.0]


def test_batch_constant_and_negative_returns() -> None:
    """Degenerate dispersion and negative wealth follow scalar policies."""
    dates = _dates(4)
    returns = np.array(
        [
            [0.001, 0.001, 0.001, 0.001],
            [-0.5, -1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    _assert_matches_scalar(returns, dates, kind="returns")
    result = batch_metrics(returns, dates, kind="returns")
    assert np.isnan(result.sharpe[0])
    assert np.isnan(result.skew[0])
    assert np.isnan(result.kurtosis[0])
    assert np.isnan(result.cagr[1])
    assert result.win_rate.tolist() == [1.0, 0.0, 0.0]


def test_batch_struct_of_arrays() -> None:
    """Every batch field is a per-row float array."""
    result = batch_metrics([[100.0, 101.0], [50.0, 49.0]], _dates(2))
    assert result.kind == "prices"
    assert result.annualization == 252.0
    for field in (
        result.total_return,
        result.cagr,
        result.mean,
        result.volatility,
        result.sharpe,
        result.sortino,
        result.max_drawdown,
        result.calmar,
        result.best,
        result.worst,
        result.win_rate,
        result.profit_factor,
        result.skew,
        result.kurtosis,
    ):
        assert field.shape == (2,)
        assert field.dtype == np.float64


def test_batch_rejects_non_positive_price_growth() -> None:
    """A non-positive first price leaves total return and CAGR undefined."""
    result = batch_metrics([[-1.0, -2.0], [-1.0, 100.0]], _dates(2))
    assert np.isnan(result.total_return).all()
    assert np.isnan(result.cagr).all()
    assert np.isnan(total_return([-1.0, -2.0]))


def test_batch_accepts_epoch_day_dates() -> None:
    """Integer dates are interpreted as epoch days at the batch boundary."""
    dates = np.array([0, 1, 2, 3], dtype=np.int64)
    result = batch_metrics([[100.0, 101.0, 102.0, 103.0]], dates)
    assert result.total_return[0] == pytest.approx(0.03)
    assert result.cagr[0] == pytest.approx(cagr(np.array([100.0, 101.0, 102.0, 103.0]), dates))


def test_batch_validation() -> None:
    """Batch inputs and options are validated."""
    dates = _dates(2)
    with pytest.raises(ValueError, match="must be 2D"):
        batch_metrics([100.0, 101.0], dates)
    with pytest.raises(ValueError, match="does not match"):
        batch_metrics([[100.0, 101.0]], _dates(3))
    with pytest.raises(ValueError, match="kind must be"):
        batch_metrics([[100.0, 101.0]], dates, kind=cast("Kind", "other"))
    with pytest.raises(ValueError, match="cagr_basis must be"):
        batch_metrics([[100.0, 101.0]], dates, cagr_basis="other")
    with pytest.raises(ValueError, match="annualization"):
        batch_metrics([[100.0, 101.0]], dates, annualization=0)
    with pytest.raises(ValueError, match="rf must be finite"):
        batch_metrics([[100.0, 101.0]], dates, rf=float("nan"))
    with pytest.raises(ValueError, match="infinity"):
        batch_metrics([[100.0, np.inf]], dates)
    with pytest.raises(ValueError, match="entirely NaN row"):
        batch_metrics([[100.0, 101.0], [np.nan, np.nan]], dates)


def test_numba_rows_match_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fused kernel reproduces every numpy-path field."""
    pytest.importorskip("numba")

    rng = np.random.default_rng(20241204)
    n_obs = 40
    returns = rng.normal(0.0004, 0.009, (6, n_obs))
    returns[0, 3] = np.nan
    returns[1, :5] = np.nan
    returns[2, -2:] = np.nan
    returns[3] = 0.0
    returns[4, 0] = -0.2
    prices = 100.0 * np.cumprod(1.0 + np.nan_to_num(returns, nan=0.0), axis=1)
    prices[1, :5] = np.nan
    dates = _dates(n_obs)
    cases = (
        lambda: batch_core.batch_metrics(returns, dates, kind="returns"),
        lambda: batch_core.batch_metrics(
            returns, dates, kind="returns", rf=0.02, annualize=False, cagr_basis="periods"
        ),
        lambda: batch_core.batch_metrics(prices, dates, kind="prices"),
        lambda: batch_core.batch_metrics(
            prices, dates, kind="prices", drawdown_baseline="explicit"
        ),
        lambda: batch_core.batch_metrics(
            prices,
            dates,
            kind="prices",
            annualize=False,
            rf=0.01,
            drawdown_baseline="explicit",
            cagr_basis="periods",
        ),
    )
    reference = [case() for case in cases]
    monkeypatch.setattr(batch_core, "_NUMBA_MIN_WORK", 0)
    for case, expected in zip(cases, reference, strict=True):
        result = case()
        for field in _BATCH_FIELDS:
            np.testing.assert_allclose(
                getattr(result, field),
                getattr(expected, field),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
                err_msg=field,
            )


def test_row_helpers_default_count_and_backend_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Helpers derive counts when not supplied; the backend imports once."""
    values = np.array([[1.0, 2.0, np.nan], [3.0, 3.0, 3.0]])
    mask = ~np.isnan(values)
    np.testing.assert_allclose(batch_core._row_mean(values, mask), [1.5, 3.0])
    np.testing.assert_allclose(batch_core._row_extreme(values, mask, maximum=True), [2.0, 3.0])
    monkeypatch.delitem(batch_core._NUMBA_STATE, "backend", raising=False)
    first = batch_core._numba_backend()
    second = batch_core._numba_backend()
    assert first is second


def test_numba_backend_missing_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable numba install disables the optional kernel."""
    monkeypatch.delitem(sys.modules, "metriq.optional.numba", raising=False)
    monkeypatch.delattr(metriq.optional, "numba", raising=False)
    monkeypatch.setitem(sys.modules, "metriq.optional.numba", None)
    monkeypatch.delitem(batch_core._NUMBA_STATE, "backend", raising=False)
    assert batch_core._numba_backend() is None
