#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

source .venv/bin/activate
source scripts/env.sh

exec python -u scripts/service_manager.py status
