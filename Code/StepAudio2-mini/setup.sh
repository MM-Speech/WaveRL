#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1

exec "${PYTHON:-python}" "$SCRIPT_DIR/../scripts/setup.py" \
  --model-dir "$SCRIPT_DIR" "$@"
