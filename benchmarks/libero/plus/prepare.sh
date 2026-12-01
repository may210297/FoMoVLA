#!/usr/bin/env bash
set -euo pipefail
: "${LIBERO_HOME:?Set LIBERO_HOME to the LIBERO-Plus checkout}"
test -s "$LIBERO_HOME/libero/libero/benchmark/task_classification.json"
python -m pip install -e "$LIBERO_HOME"
