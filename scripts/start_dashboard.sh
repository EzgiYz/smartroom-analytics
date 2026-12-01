#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cd "$PROJECT_ROOT"

source .venv/bin/activate

exec "$VIRTUAL_ENV/bin/streamlit" run \
    "$PROJECT_ROOT/src/dashboard.py" \
    "$@"
