"""pyfolio 0.10.2-compatible numeric timeseries surface.

Only returns-level analytics are implemented.  Position, transaction,
round-trip, capacity, attribution, plotting, and tear-sheet routines are out of
scope.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, cast

import numpy as np
import pandas as pd

from metriq.adapters.empyrical import stats as ep
from metriq.core import pyfolio_support as support
from metriq.core import rolling as core_rolling

APPROX_BDAYS_PER_MONTH = 21
APPROX_BDAYS_PER_YEAR = 252

_SIMPLE_STATS: tuple[tuple[str, Any], ...] = (
    ("Annual return", ep.annual_return),
    ("Cumulative returns", ep.cum_returns_final),
    ("Annual volatility", ep.annual_volatility),
    ("Sharpe ratio", ep.sharpe_ratio),
    ("Calmar ratio", ep.calmar_ratio),
    ("Stability", ep.stability_of_timeseries),
    ("Max drawdown", ep.max_drawdown),
    ("Omega ratio", ep.omega_ratio),
    ("Sortino ratio", ep.sortino_ratio),
    ("Skew", lambda data: support.scipy_skew(data.to_numpy(dtype=float))),
    ("Kurtosis", lambda data: support.scipy_kurtosis(data.to_numpy(dtype=float))),
    ("Tail ratio", ep.tail_ratio),
    ("Daily value at risk", lambda data: support.value_at_risk(data.to_numpy(dtype=float))),
)

_PERIODS = OrderedDict(
    [
        ("Dotcom", ("2000-03-10", "2000-09-10")),
        ("Lehman", ("2008-08-01", "2008-10-01")),
        ("9/11", ("2001-09-11", "2001-10-11")),
        ("US downgrade/European Debt Crisis", ("2011-08-05", "2011-09-05")),
        ("Fukushima", ("2011-03-16", "2011-04-16")),
        ("US Housing", ("2003-01-08", "2003-02-08")),
        ("EZB IR Event", ("2012-09-10", "2012-10-10")),
        ("Aug07", ("2007-08-01", "2007-09-01")),
        ("Mar08", ("2008-03-01", "2008-04-01")),
        ("Sept08", ("2008-09-01", "2008-10-01")),
        ("2009Q1", ("2009-01-01", "2009-03-01")),
        ("2009Q2", ("2009-03-01", "2009-06-01")),
        ("Flash Crash", ("2010-05-05", "2010-05-10")),
        ("Apr14", ("2014-04-01", "2014-05-01")),
        ("Oct14", ("2014-10-01", "2014-11-01")),
        ("Fall2015", ("2015-08-15", "2015-09-30")),
        ("Low Volatility Bull Market", ("2005-01-01", "2007-08-01")),
        ("GFC Crash", ("2007-08-01", "2009-04-01")),
        ("Recovery", ("2009-04-01", "2013-01-01")),
        ("New Normal", ("2013-01-01", "2018-09-21")),
        ("Covid", ("2020-02-11", "2026-12-02")),
    ]
)


def var_cov_var_normal(P: float, c: float, mu: float = 0, sigma: float = 1) -> float:  # noqa: N803
    """Return the variance-covariance normal Value at Risk."""
    return support.var_cov_var_normal(P, c, mu=mu, sigma=sigma)


def max_drawdown(returns: pd.Series) -> float:
    """Return the maximum drawdown."""
    return float(ep.max_drawdown(returns))


def annual_return(returns: pd.Series) -> float:
    """Return the annualized return."""
    return float(ep.annual_return(returns))


def annual_volatility(returns: pd.Series) -> float:
    """Return the annualized volatility."""
    return float(ep.annual_volatility(returns))


def calmar_ratio(returns: pd.Series) -> float:
    """Return the Calmar ratio."""
    return float(ep.calmar_ratio(returns))


def omega_ratio(returns: pd.Series, annual_return_threshhold: float = 0.0) -> float:
    """Return the Omega ratio."""
    return float(ep.omega_ratio(returns, required_return=annual_return_threshhold))


def sortino_ratio(returns: pd.Series, required_return: float = 0, period: str = "daily") -> float:
    """Return the Sortino ratio."""
    return float(ep.sortino_ratio(returns, required_return=required_return, period=period))


def downside_risk(returns: pd.Series, required_return: float = 0, period: str = "daily") -> float:
    """Return downside deviation."""
    return float(ep.downside_risk(returns, required_return=required_return, period=period))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0, period: str = "daily") -> float:
    """Return the Sharpe ratio."""
    return float(ep.sharpe_ratio(returns, risk_free=risk_free, period=period))


def alpha_beta(returns: pd.Series, factor_returns: pd.Series) -> np.ndarray:
    """Return annualized alpha and beta."""
    return np.asarray(ep.alpha_beta(returns, factor_returns), dtype=float)


def alpha(returns: pd.Series, factor_returns: pd.Series) -> float:
    """Return annualized alpha."""
    return float(ep.alpha(returns, factor_returns))


def beta(returns: pd.Series, factor_returns: pd.Series) -> float:
    """Return benchmark beta."""
    return float(ep.beta(returns, factor_returns))


def stability_of_timeseries(returns: pd.Series) -> float:
    """Return stability (R-squared of cumulative log returns)."""
    return float(ep.stability_of_timeseries(returns))


def tail_ratio(returns: pd.Series) -> float:
    """Return the tail ratio."""
    return float(ep.tail_ratio(returns))


def common_sense_ratio(returns: pd.Series) -> float:
    """Return pyfolio's tail-ratio times one-plus-annual-return."""
    return support.common_sense_ratio(
        returns.to_numpy(dtype=float),
        ep.annual_return(returns),
    )


def normalize(returns: pd.Series, starting_value: float = 1) -> pd.Series:
    """Return a normalized price path."""
    path = support.normalize_relative(returns.to_numpy(dtype=float), starting_value)
    return pd.Series(path, index=returns.index, name=returns.name)


def cum_returns(returns: pd.Series, starting_value: float = 0) -> pd.Series:
    """Return cumulative returns."""
    return ep.cum_returns(returns, starting_value=starting_value)


def aggregate_returns(returns: pd.Series, convert_to: str) -> pd.Series:
    """Aggregate returns by period."""
    return ep.aggregate_returns(returns, convert_to=convert_to)


def rolling_beta(
    returns: pd.Series,
    factor_returns: pd.Series | pd.DataFrame,
    rolling_window: int = 126,
) -> pd.Series | pd.DataFrame:
    """Return rolling beta."""
    if isinstance(factor_returns, pd.DataFrame):
        return pd.DataFrame(
            {
                column: core_rolling.rolling_beta(
                    returns.to_numpy(dtype=float),
                    factor_returns[column].to_numpy(dtype=float),
                    rolling_window,
                    nan_policy="propagate",
                )
                for column in factor_returns.columns
            },
            index=returns.index,
        )
    values = core_rolling.rolling_beta(
        returns.to_numpy(dtype=float),
        factor_returns.to_numpy(dtype=float),
        support.rolling_span(rolling_window),
        nan_policy="propagate",
    )
    return pd.Series(values, index=returns.index)


def rolling_regression(
    returns: pd.Series,
    factor_returns: pd.DataFrame,
    rolling_window: int = 126,
    nan_threshold: float = 0.1,
) -> pd.DataFrame:
    """Return rolling multivariate factor betas plus alpha."""
    ret_no_na = returns.dropna()
    columns = ["alpha", *factor_returns.columns.tolist()]
    index = ret_no_na.index
    # Extract numpy arrays once: per-window pandas slicing/indexing/label
    # lookups dominated the runtime (~1.25 ms per window).
    y_all = ret_no_na.to_numpy(dtype=float)
    factors_all = factor_returns.reindex(index).to_numpy(dtype=float)
    out = np.full((index.size, len(columns)), np.nan)
    for position in range(rolling_window, len(index)):
        start, stop = support.window_bounds(position, rolling_window)
        factors = factors_all[start:stop]
        if support.nan_fraction(factors) > nan_threshold:
            continue
        clean = ~np.isnan(factors).any(axis=1)
        if not clean.any():
            continue
        x = np.column_stack((np.ones(int(clean.sum())), factors[clean]))
        coefficients, *_ = np.linalg.lstsq(x, y_all[start:stop][clean], rcond=None)
        out[position] = coefficients
    rolling_risk = pd.DataFrame(out, columns=columns, index=index, dtype=float)
    rolling_risk.index.name = "dt"
    return rolling_risk


def gross_lev(positions: pd.DataFrame) -> float:
    """Raise for position data."""
    msg = "gross_lev requires position analytics"
    raise NotImplementedError(msg)


def value_at_risk(returns: pd.Series, period: str | None = None, sigma: float = 2.0) -> float:
    """Return the pyfolio mean-minus-sigma Value at Risk."""
    sample = returns if period is None else ep.aggregate_returns(returns, period)
    return support.value_at_risk(sample.to_numpy(dtype=float), sigma=sigma)


def _underwater(returns: pd.Series) -> pd.Series:
    """Return the drawdown from the running peak."""
    values = support.underwater(returns.to_numpy(dtype=float))
    return pd.Series(values, index=returns.index, name=returns.name)


def get_max_drawdown_underwater(underwater: pd.Series) -> tuple[Any, Any, Any]:
    """Return peak, valley, and recovery dates for one underwater series."""
    peak, valley, recovery = support.max_drawdown_indices(underwater.to_numpy(dtype=float))
    if peak < 0:
        return np.nan, np.nan, np.nan
    return (
        underwater.index[peak],
        underwater.index[valley],
        underwater.index[recovery] if recovery >= 0 else np.nan,
    )


def get_max_drawdown(returns: pd.Series) -> tuple[Any, Any, Any]:
    """Return peak, valley, and recovery dates for the maximum drawdown."""
    return get_max_drawdown_underwater(_underwater(returns))


def get_top_drawdowns(returns: pd.Series, top: int = 10) -> list[tuple[Any, Any, Any]]:
    """Return peak, valley, and recovery dates for the largest drawdowns."""
    triples = support.top_drawdown_indices(returns.to_numpy(dtype=float), top=top)
    result: list[tuple[Any, Any, Any]] = []
    for peak, valley, recovery in triples:
        result.append(
            (
                returns.index[peak],
                returns.index[valley],
                returns.index[recovery] if recovery >= 0 else np.nan,
            )
        )
    return result


def gen_drawdown_table(returns: pd.Series, top: int = 10) -> pd.DataFrame:
    """Return the top drawdowns table."""
    drawdown = _underwater(returns)
    rows = get_top_drawdowns(returns, top=top)
    frame = pd.DataFrame(
        index=range(top),
        columns=[
            "Net drawdown in %",
            "Peak date",
            "Valley date",
            "Recovery date",
            "Duration",
        ],
    )
    for position, (peak, valley, recovery) in enumerate(rows):
        values = drawdown.to_numpy(dtype=float)
        valley_position = cast("int", returns.index.get_loc(valley))
        frame.loc[position, "Net drawdown in %"] = support.drawdown_depth_percent(
            values, valley_position
        )
        frame.loc[position, "Peak date"] = peak
        frame.loc[position, "Valley date"] = valley
        frame.loc[position, "Recovery date"] = recovery
        frame.loc[position, "Duration"] = (
            np.nan if pd.isna(recovery) else len(pd.date_range(peak, recovery, freq="B"))
        )
    frame["Peak date"] = pd.to_datetime(frame["Peak date"])
    frame["Valley date"] = pd.to_datetime(frame["Valley date"])
    frame["Recovery date"] = pd.to_datetime(frame["Recovery date"])
    return frame


def perf_stats(
    returns: pd.Series,
    factor_returns: pd.Series | None = None,
    positions: pd.DataFrame | None = None,
    transactions: pd.DataFrame | None = None,
    turnover_denom: str = "AGB",
) -> pd.Series:
    """Return the pyfolio performance-statistics Series."""
    del turnover_denom
    if positions is not None and not positions.empty:
        msg = "perf_stats accepts returns-level data only"
        raise NotImplementedError(msg)
    if transactions is not None and not transactions.empty:
        msg = "perf_stats accepts returns-level data only"
        raise NotImplementedError(msg)
    stats = OrderedDict()
    for name, function in _SIMPLE_STATS:
        stats[name] = function(returns)
    if factor_returns is not None:
        stats["Alpha"] = ep.alpha(returns, factor_returns)
        stats["Beta"] = ep.beta(returns, factor_returns)
    return pd.Series(stats)


def calc_bootstrap(
    func: Any,
    returns: pd.Series,
    *args: Any,
    **kwargs: Any,
) -> np.ndarray:
    """Return a bootstrap sampling distribution of a scalar function."""
    n_samples = int(kwargs.pop("n_samples", 1000))
    factor_returns = kwargs.pop("factor_returns", None)
    indices = support.bootstrap_indices(len(returns), n_samples=n_samples)
    out = np.empty(n_samples, dtype=float)
    for position, sample in enumerate(indices):
        sample_returns = returns.iloc[sample].reset_index(drop=True)
        extra = ()
        if factor_returns is not None:
            extra = (factor_returns.iloc[sample].reset_index(drop=True),)
        out[position] = func(sample_returns, *extra, *args, **kwargs)
    return out


def calc_distribution_stats(x: object) -> pd.Series:
    """Return distribution statistics for bootstrap samples."""
    return pd.Series(support.distribution_stats(x))


def perf_stats_bootstrap(
    returns: pd.Series,
    factor_returns: pd.Series | None = None,
    return_stats: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return bootstrapped performance statistics."""
    values = OrderedDict()
    for name, function in _SIMPLE_STATS:
        values[name] = calc_bootstrap(function, returns, **kwargs)
    if factor_returns is not None:
        values["Alpha"] = calc_bootstrap(
            ep.alpha,
            returns,
            factor_returns=factor_returns,
            **kwargs,
        )
        values["Beta"] = calc_bootstrap(
            ep.beta,
            returns,
            factor_returns=factor_returns,
            **kwargs,
        )
    frame = pd.DataFrame(values)
    if return_stats:
        summary = frame.apply(calc_distribution_stats)
        return summary.T[["mean", "median", "5%", "95%"]]
    return frame


def rolling_volatility(returns: pd.Series, rolling_vol_window: int) -> pd.Series:
    """Return rolling volatility."""
    values = core_rolling.rolling_volatility(
        returns.to_numpy(dtype=float),
        rolling_vol_window,
        annualization=APPROX_BDAYS_PER_YEAR,
        nan_policy="propagate",
    )
    return pd.Series(values, index=returns.index, name=returns.name)


def rolling_sharpe(returns: pd.Series, rolling_sharpe_window: int) -> pd.Series:
    """Return rolling Sharpe."""
    values = core_rolling.rolling_sharpe(
        returns.to_numpy(dtype=float),
        rolling_sharpe_window,
        annualization=APPROX_BDAYS_PER_YEAR,
        nan_policy="propagate",
    )
    return pd.Series(values, index=returns.index, name=returns.name)


def simulate_paths(
    is_returns: pd.Series,
    num_days: int,
    starting_value: float = 1,
    num_samples: int = 1000,
    random_seed: int | None = None,
) -> np.ndarray:
    """Generate bootstrap return paths."""
    del starting_value
    return support.simulate_paths(
        is_returns.to_numpy(dtype=float),
        num_days,
        num_samples=num_samples,
        random_seed=random_seed,
    )


def summarize_paths(
    samples: np.ndarray,
    cone_std: float | tuple[float, ...] = (1.0, 1.5, 2.0),
    starting_value: float = 1.0,
) -> pd.DataFrame:
    """Return the upper and lower forecast-cone bounds."""
    stds, bounds = support.summarize_paths(
        samples,
        cone_std=cone_std,
        starting_value=starting_value,
    )
    columns: list[float] = []
    for value in stds:
        columns.extend([float(value), float(-value)])
    return pd.DataFrame(bounds, columns=columns)


def forecast_cone_bootstrap(  # noqa: PLR0917
    is_returns: pd.Series,
    num_days: int,
    cone_std: float | tuple[float, ...] = (1.0, 1.5, 2.0),
    starting_value: float = 1,
    num_samples: int = 1000,
    random_seed: int | None = None,
) -> pd.DataFrame:
    """Return a bootstrap forecast cone."""
    samples = simulate_paths(
        is_returns,
        num_days,
        starting_value=starting_value,
        num_samples=num_samples,
        random_seed=random_seed,
    )
    return summarize_paths(samples, cone_std=cone_std, starting_value=starting_value)


def extract_interesting_date_ranges(
    returns: pd.Series,
    periods: OrderedDict | None = None,
) -> OrderedDict:
    """Return returns sliced to the configured historical event windows."""
    selected = _PERIODS if periods is None else periods
    ranges: OrderedDict = OrderedDict()
    for name, (start, end) in selected.items():
        try:
            period = returns.loc[pd.Timestamp(start, tz="UTC") : pd.Timestamp(end, tz="UTC")]
        except Exception:  # noqa: BLE001, S112
            continue
        if len(period) == 0:
            continue
        ranges[name] = period
    return ranges
