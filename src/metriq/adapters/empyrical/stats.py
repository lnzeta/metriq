"""empyrical 0.7.3-compatible numeric wrappers over the metriq core.

The module only maps pandas/numpy containers to core functions and formats the
results.  It never imports the upstream ``empyrical`` package.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from metriq.adapters.empyrical import _gpd_legacy
from metriq.adapters.empyrical.periods import DAILY
from metriq.core import benchmark as core_benchmark
from metriq.core import empyrical_support as support
from metriq.core import metrics as core_metrics
from metriq.core import rolling as core_rolling

if TYPE_CHECKING:
    from metriq.core.types import FloatArray


def _values(data: object) -> FloatArray:
    """Return a numeric numpy view without copying when unnecessary."""
    if isinstance(data, pd.Series):
        return data.to_numpy(dtype=np.float64, na_value=np.nan)
    if isinstance(data, pd.DataFrame):
        msg = "this helper requires one series; map DataFrame columns first"
        raise TypeError(msg)
    return np.asarray(data, dtype=np.float64)


def _map(data: object, function: Any) -> Any:
    """Apply a scalar function to a Series or to every DataFrame column."""
    if isinstance(data, pd.DataFrame):
        return pd.Series(
            {column: function(data[column]) for column in data.columns},
            dtype=np.float64,
        )
    return function(data)


def _out(result: object, out: object | None) -> Any:
    """Write a result into an explicit output buffer when one is supplied."""
    if out is None:
        return result
    array = np.asarray(out)
    np.copyto(array, np.asarray(result, dtype=np.float64))
    return out


def _series_like(values: object, template: object) -> Any:
    """Wrap an array as a Series when the input was a Series."""
    if isinstance(template, pd.Series):
        return pd.Series(np.asarray(values), index=template.index)
    return values


def _rolling_like(values: object, template: object, window: int) -> Any:
    """Wrap a sliced rolling result with the matching template index."""
    if isinstance(template, pd.Series):
        return pd.Series(
            np.asarray(values),
            index=template.index[support.rolling_start(window) :],
        )
    return values


def _align_pair(returns: object, benchmark: object) -> tuple[object, object]:
    """Align two pandas inputs on their common index or validate array sizes."""
    if isinstance(returns, pd.Series) and isinstance(benchmark, pd.Series):
        return returns.align(benchmark, join="inner")
    if isinstance(returns, pd.DataFrame) and isinstance(benchmark, pd.Series):
        return returns.align(benchmark, axis=0, join="inner")
    left = np.asarray(returns)
    right = np.asarray(benchmark)
    if left.size != right.size:
        msg = "returns and factor_returns must have the same length"
        raise ValueError(msg)
    return returns, benchmark


def annualization_factor(period: str = DAILY, annualization: float | None = None) -> float:
    """Return the annualization factor for a period name or explicit value."""
    return support.annualization_factor(period, annualization)


def simple_returns(prices: object) -> Any:
    """Return simple returns without the initial baseline row."""
    if isinstance(prices, pd.DataFrame):
        return pd.DataFrame(
            {column: support.simple_returns(_values(prices[column])) for column in prices.columns},
            index=prices.index[1:],
            columns=prices.columns,
        )
    result = support.simple_returns(_values(prices))
    if isinstance(prices, pd.Series):
        return pd.Series(result, index=prices.index[1:], name=prices.name)
    return result


def cum_returns(
    returns: object,
    starting_value: float = 0,
    out: object | None = None,
) -> Any:
    """Return cumulative returns."""
    if isinstance(returns, pd.DataFrame):
        result = pd.DataFrame(
            {
                column: support.cum_returns(_values(returns[column]), starting_value)
                for column in returns.columns
            },
            index=returns.index,
            columns=returns.columns,
        )
        return _out(result.to_numpy(), out) if out is not None else result
    result = support.cum_returns(_values(returns), starting_value)
    return _out(_series_like(result, returns), out)


def cum_returns_final(returns: object, starting_value: float = 0) -> Any:
    """Return the terminal cumulative return."""
    return _map(returns, lambda data: support.cum_returns_final(_values(data), starting_value))


def aggregate_returns(returns: object, convert_to: str) -> Any:
    """Aggregate returns by ISO week, month, or year."""
    if not isinstance(returns, pd.Series):
        msg = "aggregate_returns requires a pandas Series in the adapter"
        raise TypeError(msg)
    index = returns.index
    if not isinstance(index, pd.DatetimeIndex):
        msg = "aggregate_returns requires a DatetimeIndex"
        raise TypeError(msg)
    values, dates = support.aggregate_returns(
        _values(returns),
        index.to_numpy(dtype="datetime64[ns]"),
        convert_to,
    )
    labels = support.aggregate_labels(dates, convert_to)
    if str(convert_to).lower() == "yearly":
        index: pd.Index = pd.Index(labels)
    else:
        index = pd.MultiIndex.from_tuples(cast("list[tuple[int, int]]", labels))
    return pd.Series(values, index=index, name=returns.name)


def drawdown_series(returns: object, out: object | None = None) -> Any:
    """Return the drawdown series from returns."""
    drawdown = support.drawdown_series(_values(returns))
    return _out(_series_like(drawdown, returns), out)


def max_drawdown(returns: object, out: object | None = None) -> Any:
    """Return the maximum drawdown."""
    result = _map(returns, lambda data: support.max_drawdown(_values(data)))
    return _out(result, out)


def annual_return(
    returns: object,
    period: str = DAILY,
    annualization: float | None = None,
) -> Any:
    """Return the row-count annualized return."""
    factor = annualization_factor(period, annualization)
    return _map(returns, lambda data: support.annual_return(_values(data), factor))


def cagr(
    returns: object,
    period: str = DAILY,
    annualization: float | None = None,
) -> Any:
    """Return the compound annual growth rate."""
    return annual_return(returns, period=period, annualization=annualization)


def annual_volatility(
    returns: object,
    period: str = DAILY,
    alpha: float = 2.0,
    annualization: float | None = None,
    out: object | None = None,
) -> Any:
    """Return annualized volatility."""
    factor = annualization_factor(period, annualization)
    result = _map(
        returns,
        lambda data: support.annual_volatility(_values(data), factor, alpha),
    )
    return _out(result, out)


def sharpe_ratio(
    returns: object,
    risk_free: float = 0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
) -> Any:
    """Return the Sharpe ratio with a per-period risk-free rate."""
    factor = annualization_factor(period, annualization)
    result = _map(
        returns,
        lambda data: support.sharpe_ratio(_values(data), float(risk_free), factor),
    )
    return _out(result, out)


def sortino_ratio(
    returns: object,
    required_return: float = 0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
    _downside_risk: float | None = None,
) -> Any:
    """Return the Sortino ratio."""
    factor = annualization_factor(period, annualization)
    result = _map(
        returns,
        lambda data: support.sortino_ratio(_values(data), float(required_return), factor),
    )
    return _out(result, out)


def downside_risk(
    returns: object,
    required_return: float = 0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
) -> Any:
    """Return downside deviation below a required return."""
    factor = annualization_factor(period, annualization)
    result = _map(
        returns,
        lambda data: core_benchmark.downside_risk(
            _values(data),
            required_return=float(required_return),
            annualization=factor,
        ),
    )
    return _out(result, out)


def calmar_ratio(
    returns: object,
    period: str = DAILY,
    annualization: float | None = None,
) -> Any:
    """Return the Calmar ratio."""
    factor = annualization_factor(period, annualization)
    return _map(returns, lambda data: support.calmar_ratio(_values(data), factor))


def omega_ratio(
    returns: object,
    risk_free: float = 0.0,
    required_return: float = 0.0,
    annualization: float = 252,
) -> Any:
    """Return the Omega ratio."""
    return _map(
        returns,
        lambda data: support.omega_ratio(
            _values(data),
            float(risk_free),
            float(required_return),
            float(annualization),
        ),
    )


def excess_sharpe(returns: object, factor_returns: object, out: object | None = None) -> Any:
    """Return the per-period excess Sharpe ratio."""
    left, right = _align_pair(returns, factor_returns)
    result = _map(
        left,
        lambda data: core_benchmark.excess_sharpe(
            _values(data),
            _values(right),
        ),
    )
    return _out(result, out)


def alpha_beta(  # noqa: PLR0917
    returns: object,
    factor_returns: object,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
) -> Any:
    """Return annualized alpha and beta."""
    left, right = _align_pair(returns, factor_returns)
    return alpha_beta_aligned(
        left,
        right,
        risk_free=risk_free,
        period=period,
        annualization=annualization,
        out=out,
    )


def alpha_beta_aligned(  # noqa: PLR0917
    returns: object,
    factor_returns: object,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
) -> Any:
    """Return annualized alpha and beta from already aligned inputs."""
    factor = annualization_factor(period, annualization)
    if isinstance(returns, pd.DataFrame):
        result = np.empty((returns.shape[1], 2), dtype=np.float64)
        for position, column in enumerate(returns.columns):
            result[position] = core_benchmark.alpha_beta(
                _values(returns[column]),
                _values(factor_returns[column])
                if isinstance(factor_returns, pd.DataFrame)
                else _values(factor_returns),
                risk_free=float(risk_free),
                annualization=factor,
                ddof=0,
                alpha_basis="geometric",
            )
    else:
        result = np.asarray(
            core_benchmark.alpha_beta(
                _values(returns),
                _values(factor_returns),
                risk_free=float(risk_free),
                annualization=factor,
                ddof=0,
                alpha_basis="geometric",
            ),
            dtype=np.float64,
        )
    return _out(result, out)


def alpha(  # noqa: PLR0917
    returns: object,
    factor_returns: object,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
    _beta: float | None = None,
) -> Any:
    """Return annualized alpha."""
    left, right = _align_pair(returns, factor_returns)
    result = _map(
        left,
        lambda data: core_benchmark.alpha_beta(
            _values(data),
            _values(right),
            risk_free=float(risk_free),
            annualization=annualization_factor(period, annualization),
            ddof=0,
            alpha_basis="geometric",
        )[0],
    )
    return _out(result, out)


def beta(
    returns: object,
    factor_returns: object,
    risk_free: float = 0.0,
    out: object | None = None,
) -> Any:
    """Return benchmark beta."""
    left, right = _align_pair(returns, factor_returns)
    result = _map(
        left,
        lambda data: core_benchmark.alpha_beta(
            _values(data),
            _values(right),
            risk_free=float(risk_free),
            annualization=252.0,
            ddof=0,
            alpha_basis="geometric",
        )[1],
    )
    return _out(result, out)


def alpha_aligned(  # noqa: PLR0917
    returns: object,
    factor_returns: object,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    out: object | None = None,
    _beta: float | None = None,
) -> Any:
    """Return annualized alpha from aligned inputs."""
    return alpha(
        returns,
        factor_returns,
        risk_free=risk_free,
        period=period,
        annualization=annualization,
        out=out,
        _beta=_beta,
    )


def beta_aligned(
    returns: object,
    factor_returns: object,
    risk_free: float = 0.0,
    out: object | None = None,
) -> Any:
    """Return beta from aligned inputs."""
    return beta(returns, factor_returns, risk_free=risk_free, out=out)


def stability_of_timeseries(returns: object) -> Any:
    """Return the R-squared of cumulative log returns against time."""
    return _map(returns, lambda data: core_benchmark.stability_of_timeseries(_values(data)))


def tail_ratio(returns: object) -> Any:
    """Return the upper-tail to lower-tail ratio."""
    return _map(returns, lambda data: core_metrics.tail_ratio(_values(data)))


def capture(
    returns: object,
    factor_returns: object,
    period: str = DAILY,
) -> Any:
    """Return the annualized capture ratio."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(period, None)
    return _map(
        left,
        lambda data: core_benchmark.capture(
            _values(data),
            _values(right),
            annualization=factor,
        ),
    )


def up_capture(returns: object, factor_returns: object, **kwargs: Any) -> Any:
    """Return capture in non-negative benchmark periods."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    return _map(
        left,
        lambda data: core_benchmark.up_capture(
            _values(data),
            _values(right),
            annualization=factor,
        ),
    )


def down_capture(returns: object, factor_returns: object, **kwargs: Any) -> Any:
    """Return capture in negative benchmark periods."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    return _map(
        left,
        lambda data: core_benchmark.down_capture(
            _values(data),
            _values(right),
            annualization=factor,
        ),
    )


def up_down_capture(returns: object, factor_returns: object, **kwargs: Any) -> Any:
    """Return the ratio of up capture to down capture."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    return _map(
        left,
        lambda data: core_benchmark.up_down_capture(
            _values(data),
            _values(right),
            annualization=factor,
        ),
    )


def batting_average(returns: object, factor_returns: object) -> pd.Series:
    """Return overall, up-market, and down-market batting averages."""
    left, right = _align_pair(returns, factor_returns)
    if isinstance(left, pd.DataFrame):
        msg = "batting_average requires one return series"
        raise TypeError(msg)
    result = core_benchmark.batting_average(_values(left), _values(right))
    return pd.Series(
        {
            "batting average": result.overall,
            "up market": result.up_market,
            "down market": result.down_market,
        }
    )


def up_alpha_beta(returns: object, factor_returns: object, **kwargs: Any) -> Any:
    """Return alpha and beta in non-negative benchmark periods."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = core_benchmark.up_alpha_beta(
        _values(left),
        _values(right),
        risk_free=float(kwargs.get("risk_free", 0.0)),
        annualization=factor,
        ddof=0,
    )
    return np.asarray(result, dtype=np.float64)


def down_alpha_beta(returns: object, factor_returns: object, **kwargs: Any) -> Any:
    """Return alpha and beta in negative benchmark periods."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = core_benchmark.down_alpha_beta(
        _values(left),
        _values(right),
        risk_free=float(kwargs.get("risk_free", 0.0)),
        annualization=factor,
        ddof=0,
    )
    return np.asarray(result, dtype=np.float64)


def beta_fragility_heuristic(returns: object, factor_returns: object) -> Any:
    """Return the beta-fragility heuristic."""
    left, right = _align_pair(returns, factor_returns)
    return _map(
        left,
        lambda data: core_benchmark.beta_fragility_heuristic(
            _values(data),
            _values(right),
        ),
    )


def beta_fragility_heuristic_aligned(returns: object, factor_returns: object) -> Any:
    """Return the beta-fragility heuristic from aligned inputs."""
    return beta_fragility_heuristic(returns, factor_returns)


def gpd_risk_estimates(returns: object, var_p: float = 0.01) -> Any:
    """Estimate VaR and expected shortfall with the legacy empyrical GPD fit."""
    if isinstance(returns, pd.Series):
        return pd.Series(_gpd_legacy.gpd_risk_estimates(_values(returns), var_p=var_p))
    if isinstance(returns, pd.DataFrame):
        return pd.DataFrame(
            {
                column: _gpd_legacy.gpd_risk_estimates(_values(returns[column]), var_p=var_p)
                for column in returns.columns
            }
        )
    return _gpd_legacy.gpd_risk_estimates(_values(returns), var_p=var_p)


def gpd_risk_estimates_aligned(returns: object, var_p: float = 0.01) -> Any:
    """Estimate GPD tail risk from aligned input."""
    return gpd_risk_estimates(returns, var_p=var_p)


def value_at_risk(returns: object, cutoff: float = 0.05) -> Any:
    """Return the empirical value at risk."""
    return _map(returns, lambda data: support.value_at_risk(_values(data), cutoff))


def conditional_value_at_risk(returns: object, cutoff: float = 0.05) -> Any:
    """Return the empirical conditional value at risk."""
    return _map(
        returns,
        lambda data: support.conditional_value_at_risk(_values(data), cutoff),
    )


def _rolling(
    returns: object,
    window: int,
    function: Any,
) -> Any:
    """Return a rolling result sliced to empyrical's output alignment."""
    if isinstance(returns, pd.DataFrame):
        return pd.DataFrame(
            {
                column: function(_values(returns[column]))[support.rolling_start(window) :]
                for column in returns.columns
            },
            index=returns.index[support.rolling_start(window) :],
            columns=returns.columns,
        )
    result = function(_values(returns))[support.rolling_start(window) :]
    if isinstance(returns, pd.Series):
        return pd.Series(result, index=returns.index[support.rolling_start(window) :])
    return result


def roll_annual_volatility(
    arr: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll annualized volatility."""
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = _rolling(
        arr,
        window,
        lambda data: core_rolling.rolling_volatility(
            data,
            window,
            annualization=factor,
            nan_policy="omit",
        ),
    )
    return _out(result, out)


def roll_sharpe_ratio(
    arr: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll the Sharpe ratio."""
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = _rolling(
        arr,
        window,
        lambda data: core_rolling.rolling_sharpe(
            data,
            window,
            rf=float(kwargs.get("risk_free", 0.0)),
            annualization=factor,
            nan_policy="omit",
        ),
    )
    return _out(result, out)


def roll_sortino_ratio(
    arr: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll the Sortino ratio."""
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = _rolling(
        arr,
        window,
        lambda data: core_rolling.rolling_sortino(
            data,
            window,
            required_return=float(kwargs.get("required_return", 0.0)),
            annualization=factor,
            nan_policy="omit",
        ),
    )
    return _out(result, out)


def roll_max_drawdown(
    arr: object,
    window: int,
    out: object | None = None,
) -> Any:
    """Roll the maximum drawdown."""
    result = _rolling(
        arr,
        window,
        lambda data: core_rolling.rolling_max_drawdown(data, window, nan_policy="omit"),
    )
    return _out(result, out)


def roll_cagr(
    arr: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll the compound annual growth rate."""
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = _rolling(
        arr,
        window,
        lambda data: core_rolling.rolling_cagr(
            data,
            window,
            annualization=factor,
            nan_policy="omit",
        ),
    )
    return _out(result, out)


def roll_downside_risk(
    arr: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll downside risk."""
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = _rolling(
        arr,
        window,
        lambda data: core_rolling.rolling_downside_risk(
            data,
            window,
            required_return=float(kwargs.get("required_return", 0.0)),
            annualization=factor,
            nan_policy="omit",
        ),
    )
    return _out(result, out)


def roll_downsize_risk(*args: Any, **kwargs: Any) -> Any:
    """Deprecated empyrical typo alias for :func:`roll_downside_risk`."""
    return roll_downside_risk(*args, **kwargs)


def roll_excess_sharpe(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
) -> Any:
    """Roll the excess Sharpe ratio."""
    left, right = _align_pair(returns, factor_returns)
    result = core_rolling.rolling_excess_sharpe(
        _values(left),
        _values(right),
        window,
        nan_policy="omit",
    )[support.rolling_start(window) :]
    return _out(_rolling_like(result, returns, window), out)


def roll_beta(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll beta."""
    del kwargs
    left, right = _align_pair(returns, factor_returns)
    result = core_rolling.rolling_beta(
        _values(left),
        _values(right),
        window,
        ddof=0,
        nan_policy="omit",
    )[support.rolling_start(window) :]
    return _out(_rolling_like(result, returns, window), out)


def roll_alpha(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll alpha."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = core_rolling.rolling_alpha(
        _values(left),
        _values(right),
        window,
        risk_free=float(kwargs.get("risk_free", 0.0)),
        annualization=factor,
        ddof=0,
        nan_policy="omit",
    )[support.rolling_start(window) :]
    return _out(_rolling_like(result, returns, window), out)


def roll_alpha_beta(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll alpha and beta."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    alpha_values, beta_values = core_rolling.rolling_alpha_beta(
        _values(left),
        _values(right),
        window,
        risk_free=float(kwargs.get("risk_free", 0.0)),
        annualization=factor,
        ddof=0,
        nan_policy="omit",
    )
    result = np.column_stack((alpha_values, beta_values))[support.rolling_start(window) :]
    return _out(result, out)


def roll_up_capture(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll up-market capture."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = core_rolling.rolling_up_capture(
        _values(left),
        _values(right),
        window,
        annualization=factor,
        nan_policy="omit",
    )[support.rolling_start(window) :]
    return _out(_rolling_like(result, returns, window), out)


def roll_down_capture(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll down-market capture."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = core_rolling.rolling_down_capture(
        _values(left),
        _values(right),
        window,
        annualization=factor,
        nan_policy="omit",
    )[support.rolling_start(window) :]
    return _out(_rolling_like(result, returns, window), out)


def roll_up_down_capture(
    returns: object,
    factor_returns: object,
    window: int,
    out: object | None = None,
    **kwargs: Any,
) -> Any:
    """Roll up/down capture."""
    left, right = _align_pair(returns, factor_returns)
    factor = annualization_factor(str(kwargs.get("period", DAILY)), None)
    result = core_rolling.rolling_up_down_capture(
        _values(left),
        _values(right),
        window,
        annualization=factor,
        nan_policy="omit",
    )[support.rolling_start(window) :]
    return _out(_rolling_like(result, returns, window), out)


def roll_alpha_aligned(*args: Any, **kwargs: Any) -> Any:
    """Compatibility alias for :func:`roll_alpha` on aligned inputs."""
    return roll_alpha(*args, **kwargs)


def roll_beta_aligned(*args: Any, **kwargs: Any) -> Any:
    """Compatibility alias for :func:`roll_beta` on aligned inputs."""
    return roll_beta(*args, **kwargs)


def roll_alpha_beta_aligned(*args: Any, **kwargs: Any) -> Any:
    """Compatibility alias for :func:`roll_alpha_beta` on aligned inputs."""
    return roll_alpha_beta(*args, **kwargs)
