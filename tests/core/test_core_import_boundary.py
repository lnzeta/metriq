"""The core engine must never import pandas."""

from __future__ import annotations

import subprocess
import sys

_CHECK = """\
import sys

import metriq
import metriq.core

loaded = sorted(name for name in sys.modules if name == "pandas" or name.startswith("pandas."))
assert not loaded, loaded
print(metriq.__version__)
"""


def test_core_import_is_pandas_free() -> None:
    """Importing the engine in a fresh interpreter leaves pandas unloaded."""
    subprocess.run([sys.executable, "-c", _CHECK], check=True, capture_output=True, text=True)
