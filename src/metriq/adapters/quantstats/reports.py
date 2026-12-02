"""quantstats 0.0.86-compatible numeric reports.

Only the numeric metrics table is implemented.  HTML reports, plots, and
ticker downloads raise ``NotImplementedError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from metriq.adapters.quantstats import stats as _stats

if TYPE_CHECKING:
    import pandas as pd


def metrics(  # noqa: PLR0917
    returns: Any,
    benchmark: Any = None,
    rf: Any = 0.0,
    display: bool = True,
    mode: str = "basic",
    sep: bool = False,
    compounded: bool = True,
    periods: int = 252,
    annualize: bool = True,
    match_dates: bool = False,
    prepare_returns: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return the quantstats numeric metrics table."""
    return _stats.metrics_table(
        returns,
        benchmark=benchmark,
        rf=rf,
        display=display,
        mode=mode,
        sep=sep,
        compounded=compounded,
        periods=periods,
        annualize=annualize,
        match_dates=match_dates,
        prepare_returns=prepare_returns,
        **kwargs,
    )


def _unsupported(name: str) -> None:
    """Raise for a report surface that requires plotting or downloads."""
    msg = f"report {name!r} is not part of the numeric API; use metrics()"
    raise NotImplementedError(msg)


def html(*args: Any, **kwargs: Any) -> None:
    """Raise for HTML report paths."""
    del args, kwargs
    _unsupported("html")


def full(*args: Any, **kwargs: Any) -> None:
    """Raise for full tear sheets."""
    del args, kwargs
    _unsupported("full")


def basic(*args: Any, **kwargs: Any) -> None:
    """Raise for basic tear sheets."""
    del args, kwargs
    _unsupported("basic")


def plots(*args: Any, **kwargs: Any) -> None:
    """Raise for plot paths."""
    del args, kwargs
    _unsupported("plots")
