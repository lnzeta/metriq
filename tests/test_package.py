"""Package metadata tests."""

from __future__ import annotations

from importlib.metadata import version

import metriq


def test_version_matches_metadata() -> None:
    """Keep the package version in sync with installed metadata."""
    assert metriq.__version__ == version("metriq")
