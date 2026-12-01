#!/usr/bin/env bash
set -euo pipefail
dest=${1:?pass the LIBERO dataset directory}
for suite in spatial object goal 10; do
    name="libero_${suite}_no_noops_1.0.0_lerobot"
    hf download "IPEC-COMMUNITY/$name" --repo-type dataset --local-dir "$dest/$name"
    cp "$(dirname "$0")/modality.json" "$dest/$name/meta/modality.json"
done
