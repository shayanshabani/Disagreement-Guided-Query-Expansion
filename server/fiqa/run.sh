#!/usr/bin/env bash
# One command for everything: bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed"; exit 1; }

# PyTorch build that fits the NVIDIA driver (TORCH_INDEX=... overrides it)
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1 || true)
if [ -z "${TORCH_INDEX:-}" ] && [[ "$driver" =~ ^[0-9]+$ ]]; then
    if   [ "$driver" -lt 570 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu126
    elif [ "$driver" -lt 580 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu128
    fi
fi
echo "NVIDIA driver: ${driver:-not found}, PyTorch from: ${TORCH_INDEX:-pypi.org}"

if [ ! -f venv/.ready ]; then
    python3 -m venv venv
    ./venv/bin/pip install --no-cache-dir --upgrade pip
    ./venv/bin/pip install --no-cache-dir ${TORCH_INDEX:+--index-url "$TORCH_INDEX"} torch
    ./venv/bin/pip install --no-cache-dir "sentence-transformers>=4.0,<=6.3.0" "transformers<=5.27.1"
    touch venv/.ready
fi
./venv/bin/python -u run_gpu.py 2>&1 | tee -a log.txt
