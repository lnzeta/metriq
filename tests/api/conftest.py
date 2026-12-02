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
