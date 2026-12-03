#!/usr/bin/env bash
# All quality gates in one command: lint, format, strict types, tests with coverage (>= 85 %).
#
#   scripts/check.sh          unit tests only: fast, no models, no Ollama
#   scripts/check.sh --all    also the integration suite: real models + a running Ollama
#                             with qwen3:4b and qwen3:1.7b (see tests/README.md)
set -euo pipefail
cd "$(dirname "$0")/.."

markers="not integration"
if [[ "${1:-}" == "--all" ]]; then
    markers=""
fi

uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy
uv run pytest -m "$markers" --cov=invoice_rag --cov-report=term-missing
