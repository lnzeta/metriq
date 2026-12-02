#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f coverage.xml ]]; then
    echo "coverage.xml not found; run 'uv run poe coverage' first" >&2
    exit 1
fi

if [[ "${GITHUB_EVENT_NAME:-}" == "pull_request" ]]; then
    base_ref="origin/main"
else
    base_ref="$(git describe --tags --abbrev=0 --match 'v[0-9]*' 2>/dev/null || true)"
fi
base_ref="${base_ref:-origin/main}"

if ! git rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null; then
    echo "coverage base ${base_ref} not found; fetch tags and origin/main" >&2
    exit 1
fi

diff-cover coverage.xml --compare-branch="${base_ref}" --fail-under=100
