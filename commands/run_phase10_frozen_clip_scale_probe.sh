#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/phase10_frozen_clip_scale_probe.py --device cuda --batch-size 32 --num-workers 0
