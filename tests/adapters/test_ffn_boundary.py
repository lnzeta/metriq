"""Import-boundary tests for the ffn adapter."""

from __future__ import annotations

import subprocess
import sys

_CHECK_OFFICIAL = """\
import sys
import metriq
assert "metriq.adapters" not in sys.modules
assert not any(name == "ffn" or name.startswith("ffn.") for name in sys.modules)
print(metriq.__version__)
"""

_CHECK_ADAPTER = """\
import sys
import metriq.adapters.ffn
assert not any(name == "ffn" or name.startswith("ffn.") for name in sys.modules)
import pandas as pd
assert pd.Series.calc_perf_stats is not None
assert pd.Series.to_returns is not None
"""


def test_official_import_does_not_load_adapters() -> None:
    """The official package never imports adapters or the upstream oracle."""
    subprocess.run(
        [sys.executable, "-c", _CHECK_OFFICIAL], check=True, capture_output=True, text=True
    )


def test_adapter_import_does_not_load_upstream_ffn() -> None:
    """The adapter imports pandas and its own engine, never upstream ffn."""
    subprocess.run(
        [sys.executable, "-c", _CHECK_ADAPTER], check=True, capture_output=True, text=True
    )
