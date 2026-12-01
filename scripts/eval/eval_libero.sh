#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m benchmarks.libero.eval_files.eval_libero "$@"
