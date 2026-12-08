#!/usr/bin/env bash
set -euo pipefail
HY_SMI_BIN="${HY_SMI_PATH:-}"
if [[ -z "$HY_SMI_BIN" ]]; then
    if [[ -x "/opt/hyhal/bin/hy-smi" ]]; then
        HY_SMI_BIN="/opt/hyhal/bin/hy-smi"
    elif command -v hy-smi >/dev/null 2>&1; then
        HY_SMI_BIN="hy-smi"
    else
        echo "hy-smi not found (checked HY_SMI_PATH, /opt/hyhal/bin/hy-smi, and PATH)" >&2
        exit 1
    fi
fi
"$HY_SMI_BIN"
GPU_COUNT=$("${PYTHON_BIN:-.venv/bin/python}" -c 'import torch; print(torch.cuda.device_count())')
AVAILABLE_GPUS=$(seq -s, 0 "$((GPU_COUNT - 1))")
echo "Available GPUs: $AVAILABLE_GPUS"
