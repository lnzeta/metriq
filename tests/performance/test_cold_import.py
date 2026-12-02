"""Report-only cold import benchmark."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.performance

SAMPLES = 5


def _cold_import_seconds() -> float:
    start = time.perf_counter()
    subprocess.run([sys.executable, "-c", "import metriq"], check=True, capture_output=True)
    return time.perf_counter() - start


def test_cold_import_median() -> None:
    """Report the median cold import time without enforcing a threshold."""
    timings = sorted(_cold_import_seconds() for _ in range(SAMPLES))
    median = timings[SAMPLES // 2]
    print(f"cold import median: {median * 1000:.1f} ms")
