#!/usr/bin/env bash
set -euo pipefail

IXSMI_OUT="$(ixsmi)"
printf '%s\n' "$IXSMI_OUT"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    if [[ -x /flagos/bin/python3 ]]; then
        PYTHON_BIN="/flagos/bin/python3"
    else
        PYTHON_BIN="python3"
    fi
fi

AVAILABLE_GPUS=$(
    IXSMI_OUT="$IXSMI_OUT" "$PYTHON_BIN" - <<'PY'
import os
import re

import torch

count = torch.cuda.device_count()
if count <= 0:
    raise SystemExit("No BI-V150 GPU detected by torch.cuda.device_count()")
torch.cuda.get_device_name(0)

text = os.environ.get("IXSMI_OUT", "")
lines = text.splitlines()
parsed = {}
for idx, line in enumerate(lines):
    m_hdr = re.match(r"^\|\s*(\d+)\s+Iluvatar\b", line)
    if not m_hdr:
        continue
    gpu_idx = int(m_hdr.group(1))
    if idx + 1 >= len(lines):
        continue
    next_line = lines[idx + 1]
    m_mem = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*(\d+)%", next_line)
    if m_mem:
        used_mib = int(m_mem.group(1))
        total_mib = int(m_mem.group(2))
        util_pct = int(m_mem.group(3))
        free_mib = max(0, total_mib - used_mib)
        parsed[gpu_idx] = (free_mib, util_pct)

pre_pinned = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("ILUVATAR_VISIBLE_DEVICES")
if not pre_pinned and len(parsed) >= count and all(i in parsed for i in range(count)):
    ordered = sorted(
        range(count),
        key=lambda i: (
            0 if parsed[i][0] >= 4096 and parsed[i][1] <= 20 else 1,
            parsed[i][1],
            -parsed[i][0],
            i,
        ),
    )
else:
    ordered = list(range(count))

print(",".join(str(i) for i in ordered))
PY
)
echo "Available GPUs: $AVAILABLE_GPUS"
