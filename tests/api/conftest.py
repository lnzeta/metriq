"""Shared fixtures for official API tests."""

from __future__ import annotations

import numpy as np
import pytest

import metriq as fs

PRICES = np.array([100.0, 101.0, 99.0, 103.0, 102.0, 105.0, 104.0, 108.0])


def make_dates(n_obs: int) -> np.ndarray:
    """Return ``n_obs`` consecutive calendar dates as ``datetime64[ns]``."""
    start = np.datetime64("2024-01-01", "D")
    return (start + np.arange(n_obs)).astype("datetime64[ns]")


@pytest.fixture
def dates() -> np.ndarray:
    """Dates aligned with the canonical price fixture."""
    return make_dates(PRICES.size)


@pytest.fixture
def prices() -> np.ndarray:
    """A canonical price series with ups and downs."""
    return PRICES.copy()


@pytest.fixture
def prepared(prices: np.ndarray, dates: np.ndarray) -> fs.Prepared:
    """A prepared price series."""
    return fs.prepare(prices, dates=dates, kind="prices", name="NAV")


@pytest.fixture
def long_dates() -> np.ndarray:
    """Return three years of consecutive dates."""
    return make_dates(3 * 365)


@pytest.fixture
def long_prices(long_dates: np.ndarray) -> np.ndarray:
    """Return a deterministic three-year price path with gains and losses."""
    rng = np.random.default_rng(20240101)
    returns = rng.normal(0.0003, 0.01, long_dates.size)
    return 100.0 * np.cumprod(1.0 + returns)


@pytest.fixture
def long_prepared(long_prices: np.ndarray, long_dates: np.ndarray) -> fs.Prepared:
    """Return a prepared three-year price series."""
    return fs.prepare(long_prices, dates=long_dates, kind="prices", name="NAV")
