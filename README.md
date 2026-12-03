# metriq

[![CI](https://github.com/lnzeta/metriq/actions/workflows/ci.yml/badge.svg)](https://github.com/lnzeta/metriq/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/metriq.svg)](https://pypi.org/project/metriq/)
[![Python](https://img.shields.io/pypi/pyversions/metriq.svg)](https://pypi.org/project/metriq/)
[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-blue.svg)](https://github.com/lnzeta/metriq/blob/main/LICENSE)

metriq is a numpy-first library for financial performance statistics. It
provides a small, strictly validated API backed by a standalone numpy
core, plus optional compatibility adapters for existing performance-statistics
code.

- Runtime requires Python 3.12-3.14 and numpy only.
- pandas is an optional extra; the core never imports it.
- numba is optional via the `fast` extra; it is used only for large rolling
  and batch workloads where it amortizes JIT startup.
- The core and API do not import adapters or optional dependencies.

## Install

```console
pip install metriq
```

Add the `pandas` extra for pandas input or adapter use:

```console
pip install "metriq[pandas]"
```

Add the `fast` extra for optional numba acceleration of large rolling
workloads:

```console
pip install "metriq[fast]"
```

## API

The API is the primary interface. Inputs are validated on entry;
empty, all-NaN, non-monotonic, timezone-aware, and otherwise invalid samples
raise instead of being filled silently.

```python
import numpy as np

import metriq as mq

dates = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")
prepared = mq.prepare([100.0, 101.0, 99.0], dates=dates, kind="prices")

prepared.cagr()
prepared.volatility()
prepared.sharpe(rf=0.02)
prepared.sortino()
prepared.max_drawdown()

drawdown = prepared.drawdown()
drawdown.series  # numpy drawdown series
drawdown.episodes  # boundary arrays for every episode
drawdown.details  # flat start/valley/end/length/depth records

mq.cagr(prepared)  # pure functions are canonical
mq.metrics(prepared).sharpe  # lazy metrics namespace
prepared.metrics(names=["cagr", "volatility", "sharpe"])

mq.batch(np.array([[100.0, 101.0, 99.0], [100.0, 100.0, 100.0]]), dates)
```

Numpy input requires explicit `dates` (`datetime64[ns]` or integer epoch
days). A pandas `Series` with a timezone-naive `DatetimeIndex` is accepted at
the boundary; pandas is used only when the caller has already imported it.
`mq.batch` returns a `BatchMetrics` dataclass containing numpy arrays for an
`(n_series, n_obs)` matrix (plus `annualization` and `kind`) instead of
per-series pandas objects.

Extended metrics:

```python
mq.downside_risk(prepared)
mq.stability(prepared)
mq.evar(prepared, beta=0.95)
mq.edar(prepared, beta=0.95)
mq.dar(prepared, beta=0.95)
mq.cdar(prepared, beta=0.95)
mq.gini(prepared)
mq.mad(prepared)
mq.entropic_risk(prepared)
mq.first_lower_partial_moment(prepared)
mq.fourth_lower_partial_moment(prepared)

# `benchmark_returns`, `trial_sharpe_ratios`, and `other` below are assumed to
# be prepared/aligned inputs; use longer samples for rolling metrics.
benchmark = mq.prepare(benchmark_returns, dates=dates, kind="returns")
mq.capture(prepared, benchmark)
mq.up_capture(prepared, benchmark)
mq.down_capture(prepared, benchmark)
mq.up_down_capture(prepared, benchmark)
mq.batting_average(prepared, benchmark)
mq.information_ratio(prepared, benchmark)
mq.annualized_information_ratio(prepared, benchmark)
mq.alpha_beta(prepared, benchmark)
mq.alpha(prepared, benchmark)
mq.beta(prepared, benchmark)
mq.correlation(prepared, benchmark)
mq.r_squared(prepared, benchmark)
mq.treynor_ratio(prepared, benchmark)
mq.up_alpha_beta(prepared, benchmark)
mq.down_alpha_beta(prepared, benchmark)
mq.beta_fragility_heuristic(prepared, benchmark)

benchmark_metrics = prepared.compare(benchmark)
benchmark_metrics.alpha
benchmark_metrics.annualized_information_ratio

mq.tracking_error(prepared, benchmark)
mq.active_premium(prepared, benchmark)
mq.m_squared(prepared, benchmark)
mq.m_squared(prepared, benchmark, excess=True)
mq.m_squared(prepared, benchmark, sortino=True)
mq.m_squared(prepared, benchmark, return_basis="mean")

drawdown = prepared.drawdown()
drawdown.summary
drawdown.avg_drawdown
drawdown.avg_length_days
mq.avg_drawdown(prepared)
mq.avg_drawdown_days(prepared)
drawdown.duration
drawdown.avg_time_to_trough_days
drawdown.avg_recovery_days
drawdown.avg_underwater_days
drawdown.max_recovery_days
drawdown.longest_underwater_days

mq.rolling_sharpe(prepared, 60)
mq.rolling_sortino(prepared, 60)
mq.rolling_volatility(prepared, 60)
mq.rolling_downside_risk(prepared, 60)
mq.rolling_max_drawdown(prepared, 60)
mq.rolling_cagr(prepared, 60)
mq.rolling_beta(prepared, benchmark, 60)
mq.rolling_alpha(prepared, benchmark, 60)
mq.rolling_alpha_beta(prepared, benchmark, 60)
mq.rolling_capture(prepared, benchmark, 60)
mq.rolling_up_capture(prepared, benchmark, 60)
mq.rolling_down_capture(prepared, benchmark, 60)
mq.rolling_up_down_capture(prepared, benchmark, 60)
mq.rolling_excess_sharpe(prepared, benchmark, 60)
mq.rolling_correlation(prepared, benchmark, 60)

mq.probabilistic_sharpe_ratio(prepared)
mq.deflated_sharpe_ratio(prepared, trial_sharpe_ratios)
mq.expected_max_sharpe_ratio(20, 0.05)
mq.sharpe_confidence_interval(prepared, method="hac")
mq.sharpe_difference_test(prepared, other)
mq.minimum_track_record_length(prepared)
mq.min_trl(prepared)
```

`sample_weight` is available on the weighted risk primitives (`evar`, `edar`,
`dar`, `cdar`, `mad`, `entropic_risk`, and the lower partial moments).

## Adapters

Optional adapters expose compatible numeric surfaces for existing
performance-statistics code. The core and API do not depend on them.

### ffn adapter (target 1.4.1)

The adapter exposes ffn-compatible containers backed by `metriq.core`. It
accepts non-positive price levels for bankrupt or zero-price equity curves;
`returns` preserves infinite simple returns from a zero-to-positive transition,
while metrics treat those observations as missing. The API
rejects non-positive prices when `kind="prices"`; with the default
`kind="auto"`, a non-positive sample is classified as returns.

```python
import pandas as pd

from metriq.adapters import ffn as ffn_compat

prices = pd.Series(
    [100.0, 101.0, 99.0, 103.0],
    index=pd.date_range("2024-01-01", periods=4),
    name="NAV",
)
stats = ffn_compat.calc_perf_stats(prices)

stats.stats  # 46 statistics
stats.return_table
stats.lookback_returns
stats.drawdown
stats.to_csv()
stats.display()
```

### empyrical adapter (target 0.7.3)

The adapter mirrors the numeric empyrical surface for returns-level functions.

```python
import numpy as np
import pandas as pd

from metriq.adapters import empyrical as ep_compat

returns = pd.Series(
    [0.01, -0.02, 0.03, -0.01],
    index=pd.date_range("2024-01-01", periods=4),
)
benchmark = returns * 0.5

ep_compat.annual_return(returns)
ep_compat.sharpe_ratio(returns, risk_free=0.0001)
ep_compat.downside_risk(returns)
ep_compat.capture(returns, benchmark)
ep_compat.alpha_beta(returns, benchmark)
ep_compat.roll_sharpe_ratio(returns, 2)
ep_compat.gpd_risk_estimates(returns)
ep_compat.batting_average(returns, benchmark)
```

### quantstats adapter (target 0.0.86)

Import it as `qs` and access `qs.stats` and `qs.reports`:

```python
from metriq.adapters import quantstats as qs

qs.stats.cagr(returns)
qs.stats.volatility(returns)
qs.stats.sharpe(returns)
qs.stats.sortino(returns)
qs.stats.calmar(returns)
qs.stats.max_drawdown(returns)
qs.stats.var(returns)
qs.stats.win_rate(returns)
qs.stats.profit_factor(returns)
qs.stats.drawdown_details(qs.stats.to_drawdown_series(returns))

qs.reports.metrics(returns, display=False)
qs.reports.metrics(returns, benchmark=benchmark, rf=0.025, display=False)
qs.reports.metrics(returns, benchmark=benchmark, mode="full", display=False)
```

`qs.reports.metrics` returns the numeric table as computed with
`display=False`: the basic table has 39 rows, and `mode="full"` has 81 rows
with a benchmark (75 without). Without a benchmark the column is `Strategy`;
with one, the columns are `Benchmark` then `Strategy`.

The numeric `stats` surface includes rolling statistics, probabilistic
ratios, Monte Carlo functions, `greeks`, `compare`, `monthly_returns`,
`distribution`, `pct_rank`, and outlier helpers.

### pyfolio adapter (target 0.10.2)

Only the numeric `timeseries` surface is provided.

```python
from metriq.adapters import pyfolio as pf_compat

pf_compat.timeseries.perf_stats(returns)
pf_compat.timeseries.perf_stats(returns, factor_returns=benchmark)
pf_compat.timeseries.rolling_beta(returns, benchmark, 60)
pf_compat.timeseries.gen_drawdown_table(returns)
pf_compat.timeseries.perf_stats_bootstrap(returns)
```

## Scope

metriq covers returns-level and price-level performance statistics. Plotting,
report rendering, ticker downloads, and position/transaction analytics are
outside the library's scope; adapters expose the numeric surfaces documented
above.

## Performance

The core is vectorized and writes into preallocated outputs where possible.
Rolling statistics use prefix sums for decomposable moments and bounded
chunks for compounded/capture/drawdown windows.

Optional numba acceleration is available through the `fast` extra. It is
loaded lazily and only for large rolling workloads
(`n_observations * window >= 50_000_000`) that are finite and use the default
full-window semantics. Smaller calls stay on numpy so cold JIT compilation
does not dominate. Benchmarks on 300k observations with a 252-period window
show the numba path at roughly 0.2-0.3 s on a 2-core container versus 1-3 s
for the numpy fallback after compilation; first-call JIT costs about 0.2-1.5 s.
Run `uv run poe bench` for the numbers on your machine.

## Architecture

```text
core (numpy)  <-  API  <-  adapters
                      ^
                optional numba kernels (lazy)
```

- `import metriq` never imports adapters, pandas, scipy, matplotlib,
  yfinance, sklearn, tabulate, or numba.
- Adapters may map inputs, call the core engine, and format containers only.
- Explicit thinness and import-boundary tests enforce the dependency
  direction and per-adapter line budgets.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12-3.14.

```console
uv sync --all-extras
uv run poe lint
uv run poe typecheck
uv run poe test
uv run poe check         # lint + format-check + typecheck + complexity + non-slow tests
uv run poe full          # static checks + coverage + delta + bench
```

Other tasks: `format`, `format-check`, `fix`, `test-fast` (pytest-testmon over
the same selection as `test`), `static` (lint + format-check + typecheck +
complexity), `complexity` (complexipy), `coverage` (non-benchmark suite,
including slow tests), `coverage-delta` (diff-cover against
`origin/main`), `bench`, and `profile-tests` (pyinstrument over the test suite,
including slow tests but excluding performance benchmarks).

`bench` runs report-only performance comparisons on deterministic synthetic
data and prints medians plus environment versions; it enforces no timing
thresholds.
Coverage is branch-aware with a 99% floor; changed-line coverage must be 100%
against `origin/main`.
Complexity is capped at 15 by complexipy, and `ty` 0.0.114 is a blocking gate.

## License

AGPL-3.0-only. Copyright (C) 2026 lnzeta. Third-party notices are retained in
`THIRD_PARTY_LICENSES`.
