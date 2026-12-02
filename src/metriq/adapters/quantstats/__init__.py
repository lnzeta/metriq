"""quantstats 0.0.86-compatible adapter.

Numeric statistics are exposed as ``quantstats.stats`` and the numeric metrics
table as ``quantstats.reports``. The reference package is never imported.
"""

from metriq.adapters.quantstats import reports, stats

__all__ = ["reports", "stats"]
