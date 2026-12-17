#!/usr/bin/env bash
# One command for everything: bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' || {
    echo "Python 3.10 to 3.13 is needed (python3 is $(python3 --version 2>&1)). See README.txt."; exit 1; }
if [ ! -f venv/.ready ]; then
    python3 -m venv venv
    ./venv/bin/pip install --no-cache-dir --upgrade pip
    ./venv/bin/pip install --no-cache-dir vllm           # brings a matching PyTorch and Transformers
    touch venv/.ready
fi
./venv/bin/python -u run_llm.py 2>&1 | tee -a log.txt
