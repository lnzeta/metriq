"""Strict batch entry point for the official API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from metriq.core.batch import BatchMetrics, batch_metrics
from metriq.core.types import as_float64_2d, as_kind, as_scalar_float, detect_kind

if TYPE_CHECKING:
    from metriq.core.drawdown import BaselinePolicy

_DEFAULT_ANNUALIZATION = 252.0


def batch(
    navs: object,
    dates: object,
    *,
    kind: str = "auto",
    annualization: float = _DEFAULT_ANNUALIZATION,
    rf: object = 0.0,
    annualize: bool = True,
    cagr_basis: str = "calendar",
    drawdown_baseline: BaselinePolicy = "running_max",
) -> BatchMetrics:
    """Calculate metrics for every row of a price or return matrix.

    ``kind="auto"`` uses the same core heuristic as :func:`metriq.prepare`:
    any non-positive observation means returns, otherwise prices.

    Args:
        navs: ``(n_series, n_obs)`` prices or simple returns.
        dates: Shared strictly increasing dates with ``n_obs`` entries.
        kind: ``"auto"``, ``"prices"``, or ``"returns"``.
        annualization: Periods per year.
        rf: Annualized scalar risk-free rate; per-series rates are not
            supported by the batch kernel.
        annualize: Annualize mean, volatility, Sharpe, and Sortino.
        cagr_basis: ``"calendar"`` or ``"periods"``.
        drawdown_baseline: ``"running_max"`` or ``"explicit"``.

    Returns:
        A :class:`~metriq.core.batch.BatchMetrics` struct of arrays.

    Raises:
        TypeError: If ``rf`` is not a scalar.
        ValueError: If the matrix, dates, prices, or options are invalid.
    """
    array = as_float64_2d(navs, name="navs")
    try:
        rf_value = as_scalar_float(rf, name="rf")
    except TypeError as exc:
        msg = "batch rf must be a scalar"
        raise TypeError(msg) from exc
    annualization_value = as_scalar_float(annualization, name="annualization")
    resolved = detect_kind(array) if kind == "auto" else as_kind(kind)
    if resolved == "prices":
        observed = array[~np.isnan(array)]
        if bool((observed <= 0).any()):
            msg = "prices must be strictly positive where observed"
            raise ValueError(msg)
    return batch_metrics(
        array,
        dates,
        kind=resolved,
        annualization=annualization_value,
        rf=rf_value,
        annualize=annualize,
        cagr_basis=cagr_basis,
        drawdown_baseline=drawdown_baseline,
    )
