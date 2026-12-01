#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m benchmarks.robocasa.eval_files.simulation_env "$@"
