#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec accelerate launch --config_file "${ACCELERATE_CONFIG:-configs/deepspeed/deepspeed_zero2.yaml}" \
    --num_processes "${NUM_PROCESSES:-8}" --num_machines "${NUM_MACHINES:-1}" \
    --machine_rank "${MACHINE_RANK:-0}" --main_process_ip "${MAIN_PROCESS_IP:-127.0.0.1}" \
    --main_process_port "${MAIN_PROCESS_PORT:-29500}" \
    -m fomovla.training.train_fomovla --config configs/libero/fomovla_qwen3vl4b_gr00t.yaml "$@"
