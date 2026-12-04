"""Core import boundary tests."""

from __future__ import annotations

import subprocess
import sys

_FORBIDDEN = (
    "pandas",
    "scipy",
    "matplotlib",
    "metriq.adapters",
    "yfinance",
    "sklearn",
    "tabulate",
    "numba",
)

_CHECK = f"""\
import sys

import metriq

forbidden = {_FORBIDDEN!r}
loaded = sorted(
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
)
assert not loaded, loaded
print(metriq.__version__)
"""

_PANDAS_CHECK = """\
import numpy as np
import pandas as pd

import metriq as mq

series = pd.Series(
    [100.0, 101.0, 99.0, 102.0],
    index=pd.date_range("2024-01-01", periods=4),
    name="NAV",
)
prepared = mq.metrics(series)
assert prepared.name == "NAV"
assert prepared.kind == "prices"
assert np.isnan(prepared.inputs().returns()[0])
assert np.isfinite(prepared.cagr())
print(prepared.volatility())
"""


def test_core_import_is_dependency_free() -> None:
    """Importing the package in a fresh interpreter loads no optional stack."""
    subprocess.run([sys.executable, "-c", _CHECK], check=True, capture_output=True, text=True)


def test_pandas_series_prepares_in_a_fresh_interpreter() -> None:
    """A pandas Series is accepted at the boundary in a fresh process."""
    subprocess.run(
        [sys.executable, "-c", _PANDAS_CHECK],
        check=True,
        capture_output=True,
        text=True,
    )


_SMALL_ROLLING_CHECK = """\
import sys

import numpy as np

import metriq as mq

dates = np.arange(20).astype("datetime64[D]").astype("datetime64[ns]")
returns = np.linspace(0.001, 0.002, 20)
strategy = mq.metrics(returns, dates=dates, kind="returns")
benchmark = mq.metrics(returns * 0.5, dates=dates, kind="returns")
strategy.compare(benchmark).rolling_capture(2)
assert "numba" not in sys.modules, "small rolling call imported numba"
"""


def test_small_rolling_call_does_not_import_numba() -> None:
    """Numba is imported only after the large-workload eligibility check."""
    subprocess.run(
        [sys.executable, "-c", _SMALL_ROLLING_CHECK],
        check=True,
        capture_output=True,
        text=True,
    )


_SMALL_BATCH_CHECK = """\
import sys

import numpy as np

import metriq as mq

dates = np.arange(20).astype("datetime64[D]").astype("datetime64[ns]")
returns = np.linspace(0.001, 0.002, 20)
mq.batch(np.vstack([returns, returns]), dates, kind="returns")
assert "numba" not in sys.modules, "small batch call imported numba"
"""


def test_small_batch_call_does_not_import_numba() -> None:
    """Batch imports numba only after the large-workload eligibility check."""
    subprocess.run(
        [sys.executable, "-c", _SMALL_BATCH_CHECK],
        check=True,
        capture_output=True,
        text=True,
    )
