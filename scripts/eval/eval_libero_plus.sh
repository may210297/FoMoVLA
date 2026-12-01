#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m benchmarks.libero.plus.eval_libero "$@"
