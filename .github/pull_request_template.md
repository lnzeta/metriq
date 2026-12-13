## Checklist

- [ ] If this adds a core metric, it is classified in `src/metriq/api/registry.py`
      (`PUBLIC_CORE_METRICS`, `ADAPTER_ONLY_CORE_METRICS`, or
      `INTERNAL_CORE_METRICS`) and, when public, registered in `METRIC_SPECS`.
- [ ] Public-surface changes update the frozen snapshot in
      `tests/api/test_registry.py` deliberately.
- [ ] `uv run poe docs-metrics` was run when the public metric surface changed.
- [ ] `uv run poe api-surface` passes.
