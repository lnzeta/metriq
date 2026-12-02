"""quantstats 0.0.86-compatible numeric statistics over the metriq core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from metriq.adapters.quantstats import core as _core
from metriq.core import benchmark as core_benchmark
from metriq.core import dates as core_dates
from metriq.core import metrics as core_metrics
from metriq.core import montecarlo as core_montecarlo
from metriq.core import quantstats_support as support
from metriq.core import returns as core_returns
from metriq.core import rolling as core_rolling
from metriq.core import tables as core_tables

type Returns = pd.Series | pd.DataFrame

_BAYS = 252


def _values(data: pd.Series) -> np.ndarray:
    """Return a float numpy view of one pandas series."""
    return data.to_numpy(dtype=np.float64, na_value=np.nan)


def _series(data: object) -> pd.Series:
    """Validate and return a Series input."""
    return cast("pd.Series", _core._frame_or_series(data))  # noqa: SLF001


def _prepared(
    data: object,
    rf: float | pd.Series = 0.0,
    periods: int = _BAYS,
    *,
    prepare_returns: bool = True,
    apply_rf: bool = True,
) -> pd.Series:
    """Prepare one returns Series the way quantstats does."""
    series = _series(data)
    if not prepare_returns:
        return series
    values = core_returns.prepare_returns(
        _values(series),
        rf,
        annualization=periods,
        apply_rf=apply_rf,
    )
    return pd.Series(values, index=series.index, name=series.name)


def _aggregate_freq(aggregate: str | None) -> core_dates.Frequency | None:  # noqa: PLR0911
    """Translate a quantstats aggregate alias to a core frequency."""
    if aggregate is None:
        return None
    text = str(aggregate).lower()
    if text in {"d", "day", "daily"}:
        return None
    if text in {"w", "eow", "week", "weekly"}:
        return "week"
    if text in {"m", "me", "month", "monthly", "eom"}:
        return "month"
    if text in {"q", "qe", "quarter", "quarterly", "eoq"}:
        return "quarter"
    if text in {"y", "ye", "a", "year", "yearly", "eoy"}:
        return "year"
    return None


# ---- returns and distribution ------------------------------------------------


def pct_rank(prices: pd.Series, window: int = 60) -> pd.Series:
    """Return rolling percentile ranks of prices."""
    values = support.rolling_rank(_values(prices), window)
    return pd.Series(values, index=prices.index, name=prices.name)


def compsum(returns: Returns) -> pd.Series:  # type: ignore[valid-type]
    """Return the cumulative return path."""
    series = _series(returns)
    values = core_returns.compsum(_values(series), nan_policy="zero")
    return pd.Series(values, index=series.index, name=series.name)


def comp(returns: Returns) -> float:  # type: ignore[valid-type]
    """Return the compounded total return."""
    series = _series(returns)
    return float(core_returns.comp(_values(series), nan_policy="zero"))


def distribution(
    returns: Returns,  # type: ignore[valid-type]
    compounded: bool = True,
    prepare_returns: bool = True,
) -> dict[str, dict[str, list[float]]]:
    """Return the quantstats daily/weekly/monthly/quarterly/yearly payload."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    dates = _core._dates(series)  # noqa: SLF001
    return support.distribution_payload(_values(series), dates, compounded=compounded)


def expected_return(
    returns: Returns,  # type: ignore[valid-type]
    aggregate: str | None = None,
    compounded: bool = True,
) -> float:
    """Return the geometric mean return per period."""
    series = _prepared(returns)
    freq = _aggregate_freq(aggregate)
    return core_metrics.expected_return(
        _values(series),
        _core._dates(series),  # noqa: SLF001
        freq=freq,
        compounded=compounded,
    )


def geometric_mean(
    returns: Returns,  # type: ignore[valid-type]
    aggregate: str | None = None,
    compounded: bool = True,
) -> float:
    """Return the geometric mean return."""
    return expected_return(returns, aggregate, compounded)


def ghpr(
    returns: Returns,  # type: ignore[valid-type]
    aggregate: str | None = None,
    compounded: bool = True,
) -> float:
    """Return the geometric holding-period return."""
    return expected_return(returns, aggregate, compounded)


def outliers(returns: Returns, quantile: float = 0.95) -> pd.Series:  # type: ignore[valid-type]
    """Return observations above a quantile."""
    series = _prepared(returns)
    mask = support.outlier_mask(_values(series), quantile)
    return series[mask]


def remove_outliers(returns: Returns, quantile: float = 0.95) -> pd.Series:  # type: ignore[valid-type]
    """Return observations below a quantile."""
    series = _prepared(returns)
    mask = support.remove_outlier_mask(_values(series), quantile)
    return series[mask]


# ---- period statistics -------------------------------------------------------


def best(
    returns: Returns,
    aggregate: str | None = None,
    compounded: bool = True,
    prepare_returns: bool = True,
) -> float:
    """Return the best return."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.best(
        _values(series),
        _core._dates(series),  # noqa: SLF001
        freq=_aggregate_freq(aggregate),
        compounded=compounded,
    )


def worst(
    returns: Returns,
    aggregate: str | None = None,
    compounded: bool = True,
    prepare_returns: bool = True,
) -> float:
    """Return the worst return."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.worst(
        _values(series),
        _core._dates(series),  # noqa: SLF001
        freq=_aggregate_freq(aggregate),
        compounded=compounded,
    )


def consecutive_wins(returns: Returns, prepare_returns: bool = True) -> int:  # type: ignore[valid-type]
    """Return the longest winning streak."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.consecutive_wins(_values(series))


def consecutive_losses(returns: Returns, prepare_returns: bool = True) -> int:  # type: ignore[valid-type]
    """Return the longest losing streak."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.consecutive_losses(_values(series))


def exposure(returns: Returns) -> float:  # type: ignore[valid-type]
    """Return the share of non-zero periods."""
    series = _prepared(returns)
    return core_metrics.exposure(_values(series))


def win_rate(
    returns: Returns,
    aggregate: str | None = None,
    compounded: bool = True,
    prepare_returns: bool = True,
) -> Any:
    """Return the win rate."""
    return _core.win_rate(
        returns,
        aggregate=aggregate,
        compounded=compounded,
        prepare_returns=prepare_returns,
    )


def avg_return(returns: Returns, prepare_returns: bool = True) -> float:  # type: ignore[valid-type]
    """Return the mean non-zero return."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.avg_nonzero_return(_values(series))


def avg_win(returns: Returns, prepare_returns: bool = True) -> float:  # type: ignore[valid-type]
    """Return the mean winning return."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.avg_win_return(_values(series))


def avg_loss(returns: Returns, prepare_returns: bool = True) -> float:  # type: ignore[valid-type]
    """Return the mean losing return."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.avg_loss_return(_values(series))


def volatility(
    returns: Returns,
    periods: int = _BAYS,
    annualize: bool = True,
    prepare_returns: bool = True,
) -> Any:
    """Return the volatility."""
    return _core.volatility(
        returns,
        periods=periods,
        annualize=annualize,
        prepare_returns=prepare_returns,
    )


def rolling_volatility(
    returns: Returns,
    rolling_period: int = 126,
    periods_per_year: int = _BAYS,
    prepare_returns: bool = True,
) -> pd.Series:
    """Return rolling volatility."""
    series = _prepared(returns, periods=periods_per_year, prepare_returns=prepare_returns)
    values = core_rolling.rolling_volatility(
        _values(series),
        rolling_period,
        annualization=periods_per_year,
    )
    return pd.Series(values, index=series.index, name=series.name)


def implied_volatility(
    returns: Returns,
    periods: int = _BAYS,
    annualize: bool = True,
) -> float | pd.Series:
    """Return implied volatility from log returns."""
    series = _prepared(returns)
    prices = core_returns.looks_like_prices(_values(series))
    log_values = support.log_returns(_values(series), prices=prices)
    if not annualize:
        return support.log_return_std(log_values)
    values = core_rolling.rolling_volatility(
        log_values,
        periods,
        annualization=periods,
    )
    return pd.Series(values, index=series.index, name=series.name)


def autocorr_penalty(returns: Returns) -> float:  # type: ignore[valid-type]
    """Return the autocorrelation penalty."""
    series = _prepared(returns)
    return core_metrics.autocorr_penalty(_values(series))


def sharpe(
    returns: Returns,
    rf: float = 0,
    periods: int = _BAYS,
    annualize: bool = True,
    smart: bool = False,
) -> Any:
    """Return the Sharpe ratio."""
    return _core.sharpe(
        returns,
        rf=rf,
        periods=periods,
        annualize=annualize,
        smart=smart,
    )


def smart_sharpe(returns: Returns, rf: float = 0, periods: int = _BAYS) -> float:  # type: ignore[valid-type]
    """Return the autocorrelation-adjusted Sharpe ratio."""
    return sharpe(returns, rf=rf, periods=periods, smart=True)


def rolling_sharpe(  # noqa: PLR0917
    returns: Returns,
    rf: float = 0.0,
    rolling_period: int = 126,
    annualize: bool = True,
    periods_per_year: int = _BAYS,
    prepare_returns: bool = True,
) -> pd.Series:
    """Return rolling Sharpe."""
    series = _prepared(
        returns,
        rf=rf,
        periods=periods_per_year,
        prepare_returns=prepare_returns,
    )
    values = core_rolling.rolling_sharpe(
        _values(series),
        rolling_period,
        annualization=periods_per_year,
        annualize=annualize,
    )
    return pd.Series(values, index=series.index, name=series.name)


def sortino(
    returns: Returns,
    rf: float = 0,
    periods: int = _BAYS,
    annualize: bool = True,
    smart: bool = False,
) -> Any:
    """Return the Sortino ratio."""
    return _core.sortino(
        returns,
        rf=rf,
        periods=periods,
        annualize=annualize,
        smart=smart,
    )


def smart_sortino(returns: Returns, rf: float = 0, periods: int = _BAYS) -> float:  # type: ignore[valid-type]
    """Return the autocorrelation-adjusted Sortino ratio."""
    return sortino(returns, rf=rf, periods=periods, smart=True)


def rolling_sortino(
    returns: Returns,
    rf: float = 0.0,
    rolling_period: int = 126,
    annualize: bool = True,
    periods_per_year: int = _BAYS,
    **kwargs: Any,
) -> pd.Series:
    """Return rolling Sortino."""
    series = _prepared(returns, rf=rf, periods=periods_per_year)
    values = core_rolling.rolling_sortino(
        _values(series),
        rolling_period,
        annualization=periods_per_year,
        annualize=annualize,
        **kwargs,
    )
    return pd.Series(values, index=series.index, name=series.name)


def adjusted_sortino(
    returns: Returns,
    rf: float = 0,
    periods: int = _BAYS,
    annualize: bool = True,
    smart: bool = False,
) -> float:
    """Return the adjusted Sortino ratio."""
    series = _prepared(returns, rf=rf, periods=periods)
    return core_metrics.adjusted_sortino(
        _values(series),
        annualization=periods,
        annualize=annualize,
        smart=smart,
    )


def probabilistic_ratio(  # noqa: PLR0917
    series: Returns,
    rf: float = 0.0,
    base: str = "sharpe",
    periods: int = _BAYS,
    annualize: bool = False,
    smart: bool = False,
) -> float:
    """Return a probabilistic ratio for the selected base metric."""
    del annualize
    prepared = _prepared(series, rf=rf, periods=periods)
    values = _values(prepared)
    name = base.lower()
    if name == "sharpe":
        ratio = core_metrics.sharpe(values, annualize=False, smart=smart)
    elif name == "sortino":
        ratio = core_metrics.sortino(values, annualize=False, smart=smart)
    elif name == "adjusted_sortino":
        ratio = core_metrics.adjusted_sortino(values, annualize=False, smart=smart)
    else:
        msg = f"invalid base metric {base!r}"
        raise ValueError(msg)
    return support.probabilistic_ratio(ratio, values, 1.0)


def probabilistic_sharpe_ratio(
    series: Returns,
    rf: float = 0.0,
    periods: int = _BAYS,
    annualize: bool = False,
    smart: bool = False,
) -> float:
    """Return the probabilistic Sharpe ratio."""
    return probabilistic_ratio(series, rf, "sharpe", periods, annualize, smart)


def probabilistic_sortino_ratio(
    series: Returns,
    rf: float = 0.0,
    periods: int = _BAYS,
    annualize: bool = False,
    smart: bool = False,
) -> float:
    """Return the probabilistic Sortino ratio."""
    return probabilistic_ratio(series, rf, "sortino", periods, annualize, smart)


def probabilistic_adjusted_sortino_ratio(
    series: Returns,
    rf: float = 0.0,
    periods: int = _BAYS,
    annualize: bool = False,
    smart: bool = False,
) -> float:
    """Return the probabilistic adjusted Sortino ratio."""
    return probabilistic_ratio(series, rf, "adjusted_sortino", periods, annualize, smart)


def treynor_ratio(
    returns: Returns,
    benchmark: Returns,
    periods: float = _BAYS,
    rf: float = 0.0,
) -> float:
    """Return the Treynor ratio."""
    left, right = _series(returns), _series(benchmark)
    return core_metrics.treynor_ratio(
        _values(left),
        _values(right),
        rf=rf,
        annualization=int(periods),
    )


def omega(
    returns: Returns,
    rf: float = 0.0,
    required_return: float = 0.0,
    periods: int = _BAYS,
) -> float:
    """Return the Omega ratio."""
    series = _prepared(returns, rf=rf, periods=periods)
    return core_metrics.omega(
        _values(series),
        required_return=required_return,
        annualization=periods,
    )


def gain_to_pain_ratio(
    returns: Returns,
    resolution: str = "D",
) -> float:
    """Return the gain-to-pain ratio."""
    series = _prepared(returns)
    freq = _aggregate_freq(resolution)
    return core_metrics.gain_to_pain_ratio(
        _values(series),
        _core._dates(series),  # noqa: SLF001
        freq=freq,
    )


def cagr(
    returns: Returns,
    rf: float = 0.0,
    compounded: bool = True,
    periods: int = _BAYS,
) -> Any:
    """Return the CAGR."""
    return _core.cagr(returns, rf=rf, compounded=compounded, periods=periods)


def rar(
    returns: Returns,
    rf: float = 0.0,
    compounded: bool = True,
    periods: int = _BAYS,
) -> float:
    """Return the risk-adjusted return."""
    series = _prepared(returns, rf=rf, periods=periods)
    return core_metrics.risk_adjusted_return(
        _values(series),
        annualization=periods,
        cagr_periods=periods,
        compounded=compounded,
    )


def skew(returns: Returns, prepare_returns: bool = True) -> float:
    """Return skewness."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.skew(_values(series))


def kurtosis(returns: Returns, prepare_returns: bool = True) -> float:
    """Return excess kurtosis."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.kurtosis(_values(series))


def calmar(
    returns: Returns,
    prepare_returns: bool = True,
    compounded: bool = True,
    periods: int = _BAYS,
) -> Any:
    """Return the Calmar ratio."""
    if isinstance(returns, pd.DataFrame):
        return _core.calmar(
            returns,
            prepare_returns=prepare_returns,
            compounded=compounded,
            periods=periods,
        )
    series = _prepared(returns, prepare_returns=prepare_returns)
    worst = _core.max_drawdown(series)
    if not np.isnan(worst) and worst == 0.0:
        msg = "float division by zero"
        raise ZeroDivisionError(msg)
    return _core.calmar(
        returns,
        prepare_returns=prepare_returns,
        compounded=compounded,
        periods=periods,
    )


def ulcer_index(returns: Returns) -> float:
    """Return the Ulcer Index."""
    return core_metrics.ulcer_index(_values(_prepared(returns)))


def ulcer_performance_index(
    returns: Returns,
    rf: float = 0.0,
    prepare_returns: bool = True,
) -> float:
    """Return the Ulcer Performance Index."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.ulcer_performance_index(_values(series), rf=rf)


def upi(
    returns: Returns,
    rf: float = 0.0,
    prepare_returns: bool = True,
) -> float:
    """Return the Ulcer Performance Index."""
    return ulcer_performance_index(returns, rf=rf, prepare_returns=prepare_returns)


def serenity_index(
    returns: Returns,
    rf: float = 0.0,
    prepare_returns: bool = True,
) -> float:
    """Return the Serenity Index."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.serenity_index(_values(series), rf=rf)


def risk_of_ruin(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the risk of ruin."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.risk_of_ruin(_values(series))


def ror(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the risk of ruin."""
    return risk_of_ruin(returns, prepare_returns=prepare_returns)


def value_at_risk(
    returns: Returns,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
) -> Any:
    """Return parametric normal Value at Risk."""
    return _core.var(returns, sigma=sigma, confidence=confidence, prepare_returns=prepare_returns)


def var(
    returns: Returns,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
) -> Any:
    """Return parametric normal Value at Risk."""
    return value_at_risk(
        returns,
        sigma=sigma,
        confidence=confidence,
        prepare_returns=prepare_returns,
    )


def conditional_value_at_risk(
    returns: Returns,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
) -> float:
    """Return conditional Value at Risk."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.conditional_value_at_risk(
        _values(series),
        sigma=sigma,
        confidence=confidence,
    )


def cvar(
    returns: Returns,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
) -> float:
    """Return conditional Value at Risk."""
    return conditional_value_at_risk(
        returns,
        sigma=sigma,
        confidence=confidence,
        prepare_returns=prepare_returns,
    )


def expected_shortfall(
    returns: Returns,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
) -> float:
    """Return expected shortfall."""
    return conditional_value_at_risk(
        returns,
        sigma=sigma,
        confidence=confidence,
        prepare_returns=prepare_returns,
    )


def tail_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the tail ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.tail_ratio(_values(series))


def payoff_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the payoff ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.payoff_ratio(_values(series))


def win_loss_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the win-loss ratio."""
    return payoff_ratio(returns, prepare_returns=prepare_returns)


def profit_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the profit ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.profit_ratio(_values(series))


def profit_factor(returns: Returns, prepare_returns: bool = True) -> Any:
    """Return the profit factor."""
    return _core.profit_factor(returns, prepare_returns=prepare_returns)


def cpc_index(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the CPC index."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.cpc_index(_values(series))


def common_sense_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the common-sense ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.common_sense_ratio(_values(series))


def outlier_win_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the outlier win ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.outlier_win_ratio(_values(series))


def outlier_loss_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the outlier loss ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.outlier_loss_ratio(_values(series))


def recovery_factor(
    returns: Returns,
    rf: float = 0.0,
    prepare_returns: bool = True,
) -> float:
    """Return the recovery factor."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.recovery_factor(_values(series), rf=rf)


def risk_return_ratio(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the risk-return ratio."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.risk_return_ratio(_values(series))


def kelly_criterion(returns: Returns, prepare_returns: bool = True) -> float:
    """Return the Kelly fraction."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    return core_metrics.kelly_criterion(_values(series))


def r_squared(returns: Returns, benchmark: Returns, prepare_returns: bool = True) -> float:
    """Return R-squared against a benchmark."""
    left, right = _series(returns), _series(benchmark)
    if prepare_returns:
        left = _prepared(left)
        right = _prepared(right)
    return core_metrics.r_squared(_values(left), _values(right))


def r2(returns: Returns, benchmark: Returns, prepare_returns: bool = True) -> float:
    """Return R-squared against a benchmark."""
    return r_squared(returns, benchmark, prepare_returns=prepare_returns)


def information_ratio(returns: Returns, benchmark: Returns, prepare_returns: bool = True) -> float:
    """Return the information ratio."""
    left, right = _series(returns), _series(benchmark)
    if prepare_returns:
        left = _prepared(left)
        right = _prepared(right)
    return core_metrics.information_ratio(_values(left), _values(right))


def greeks(
    returns: Returns, benchmark: Returns, periods: float = 252.0, prepare_returns: bool = True
) -> pd.Series:
    """Return benchmark alpha and beta."""
    left, right = _series(returns), _series(benchmark)
    if prepare_returns:
        left = _prepared(left)
        right = _prepared(right)
    alpha_value, beta_value = core_benchmark.alpha_beta(
        _values(left),
        _values(right),
        annualization=periods,
        ddof=1,
        alpha_basis="arithmetic",
    )
    return pd.Series({"beta": beta_value, "alpha": alpha_value}).fillna(0)


def rolling_greeks(
    returns: Returns,
    benchmark: Returns,
    periods: int = 252,
    prepare_returns: bool = True,
) -> pd.DataFrame:
    """Return rolling alpha and beta."""
    left, right = _series(returns), _series(benchmark)
    if prepare_returns:
        left = _prepared(left)
        right = _prepared(right)
    alpha_values, beta_values = core_rolling.rolling_alpha_beta(
        _values(left),
        _values(right),
        periods,
        annualization=1.0,
        ddof=1,
        alpha_basis="arithmetic",
        nan_policy="omit",
    )
    return pd.DataFrame({"beta": beta_values, "alpha": alpha_values}, index=left.index)


def compare(  # noqa: PLR0917
    returns: Returns,
    benchmark: Returns,
    aggregate: str | None = None,
    compounded: bool = True,
    round_vals: int | None = None,
    prepare_returns: bool = True,
) -> pd.DataFrame:
    """Return the quantstats compare table."""
    left, right = _series(returns), _series(benchmark)
    if prepare_returns:
        left = _prepared(left)
        right = _prepared(right)
    labels, strategy, bench = core_tables.compare_table(
        _values(left),
        _values(right),
        aggregate=aggregate,
        compounded=compounded,
        round_vals=round_vals,
        dates=_core._dates(left),  # noqa: SLF001
    )
    multiplier, won = support.compare_extra(strategy, bench)
    index: pd.Index
    if aggregate is None or str(aggregate).upper() == "D":
        index = pd.DatetimeIndex(labels)
    else:
        index = pd.Index(labels)
    return pd.DataFrame(
        {"Benchmark": bench, "Returns": strategy, "Multiplier": multiplier, "Won": won},
        index=index,
    )


def monthly_returns(
    returns: Returns,
    eoy: bool = True,
    compounded: bool = True,
    prepare_returns: bool = True,
) -> pd.DataFrame:
    """Return the monthly-returns table."""
    series = _prepared(returns, prepare_returns=prepare_returns)
    table = core_tables.monthly_returns_table(
        _values(series),
        _core._dates(series),  # noqa: SLF001
        eoy=eoy,
        compounded=compounded,
    )
    columns = [str(column).upper() for column in table.months]
    return pd.DataFrame(
        table.values,
        index=[str(year) for year in table.years],
        columns=columns,
    )


def drawdown_details(drawdown: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Return drawdown episode details."""
    return _core.drawdown_details(drawdown)


def to_drawdown_series(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Return the drawdown series."""
    return _core.to_drawdown_series(returns)


def max_drawdown(prices: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Return the maximum drawdown."""
    return _core.max_drawdown(prices)


@dataclass
class MonteCarloResult:
    """Numeric Monte Carlo result compatible with quantstats."""

    data: pd.DataFrame
    original: pd.Series
    bust_threshold: float | None = None
    goal_threshold: float | None = None
    _stats: dict[str, float] | None = None
    _maxdd: dict[str, float] | None = None
    _bust_probability: float | None = None
    _goal_probability: float | None = None

    @property
    def stats(self) -> dict[str, float]:
        """Return terminal-value statistics."""
        return self._stats or {}

    @property
    def maxdd(self) -> dict[str, float]:
        """Return maximum-drawdown statistics."""
        return self._maxdd or {}

    @property
    def bust_probability(self) -> float | None:
        """Return the bust probability, or None when no threshold was set."""
        return self._bust_probability

    @property
    def goal_probability(self) -> float | None:
        """Return the goal probability, or None when no threshold was set."""
        return self._goal_probability

    def plot(self) -> None:
        """Raise for plot paths."""
        msg = "Monte Carlo plotting is outside the numeric API"
        raise NotImplementedError(msg)


def montecarlo(
    returns: Returns,
    sims: int = 1000,
    bust: float | None = None,
    goal: float | None = None,
    seed: int | None = None,
) -> MonteCarloResult:
    """Run a shuffled-return Monte Carlo simulation."""
    series = _prepared(returns)
    paths = core_montecarlo.montecarlo_paths(
        _values(series),
        sims=sims,
        seed=seed,
        bust_threshold=bust,
        goal_threshold=goal,
    )
    data, original = support.montecarlo_return_paths(paths)
    frame = pd.DataFrame(data, index=series.index)
    original_series = pd.Series(original, index=series.index, name=series.name)
    return MonteCarloResult(
        data=frame,
        original=original_series,
        bust_threshold=bust,
        goal_threshold=goal,
        _stats=support.montecarlo_terminal_stats(data[-1]),
        _maxdd=core_montecarlo.max_drawdown_stats(paths),
        _bust_probability=(
            core_montecarlo.bust_probability(paths, bust) if bust is not None else None
        ),
        _goal_probability=(
            core_montecarlo.goal_probability(paths, goal) if goal is not None else None
        ),
    )


def montecarlo_sharpe(
    returns: Returns,
    sims: int = 1000,
    rf: float = 0,
    periods: int = 252,
    seed: int | None = None,
) -> dict[str, float]:
    """Return statistics of the simulated Sharpe distribution."""
    series = _prepared(returns, rf=rf, periods=periods)
    values = core_montecarlo.montecarlo_sharpe(
        _values(series),
        sims=sims,
        rf=rf,
        periods=periods,
        seed=seed,
    )
    return support.montecarlo_distribution(values)


def montecarlo_drawdown(
    returns: Returns,
    sims: int = 1000,
    seed: int | None = None,
) -> dict[str, float]:
    """Return statistics of the simulated drawdown distribution."""
    series = _prepared(returns)
    values = core_montecarlo.montecarlo_drawdown(_values(series), sims=sims, seed=seed)
    return support.montecarlo_distribution(values)


def montecarlo_cagr(
    returns: Returns,
    sims: int = 1000,
    seed: int | None = None,
) -> dict[str, float]:
    """Return statistics of the simulated CAGR distribution."""
    series = _prepared(returns)
    values = core_montecarlo.montecarlo_cagr(_values(series), sims=sims, seed=seed)
    return support.montecarlo_distribution(values)


def metrics_table(  # noqa: PLR0917
    returns: object,
    benchmark: object | None = None,
    rf: object = 0.0,
    display: bool = False,
    mode: str = "basic",
    sep: bool = False,
    compounded: bool = True,
    periods: int = 252,
    annualize: bool = True,
    match_dates: bool = True,
    prepare_returns: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return the quantstats numeric metrics table."""
    del annualize
    return _core.metrics_table(
        cast("pd.Series | pd.DataFrame", returns),
        benchmark=cast("pd.Series | pd.DataFrame | None", benchmark),
        rf=rf,
        display=display,
        mode=cast("Any", mode),
        sep=sep,
        compounded=compounded,
        periods_per_year=int(kwargs.pop("periods_per_year", periods)),
        match_dates=match_dates,
        prepare_returns=prepare_returns,
        **kwargs,
    )
