# Changelog

All notable changes to this project are documented here.

## [Unreleased]

## [0.1.0] - 2026-12-02

### Added

- Numpy-first official API with strict input validation.
- Numeric compatibility adapters for established performance-statistics
  APIs.
- Extended risk, rolling, capture, and inference primitives.
- Optional numba acceleration for large rolling workloads, imported only after
  the workload-size eligibility check.
- Batch metrics, drawdown episodes, and a lazy metrics namespace.
- True ISO-week aggregation for quantstats weekly aliases.
- Zero-price recovery curves in the ffn adapter, with infinite simple returns
  treated as missing by metric calculations.

### Changed

- Drawdown policy arguments use behavior names: `running_max`/`explicit` for
  the series baseline and `recovery`/`underwater` for episode boundaries.

### License

- AGPL-3.0-only.
