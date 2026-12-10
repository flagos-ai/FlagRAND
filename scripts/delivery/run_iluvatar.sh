#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" && -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    export PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
else
    export PYTHON_BIN="${PYTHON_BIN:-python3}"
fi
export FLAGRAND_PERF_PROFILE="${FLAGRAND_PERF_PROFILE:-acceptance}"
export FLAGRAND_STAGES="${FLAGRAND_STAGES:-all}"
export FLAGRAND_REQUIRE_TRITON36="${FLAGRAND_REQUIRE_TRITON36:-1}"
exec bash "$PROJECT_DIR/scripts/ci/run_backend_ci.sh" iluvatar
