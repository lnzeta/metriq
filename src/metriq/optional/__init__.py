"""Optional acceleration backends.

Importing :mod:`metriq` never imports this package.  Backends are loaded
lazily only when a workload is large enough to amortize their setup cost.
"""
