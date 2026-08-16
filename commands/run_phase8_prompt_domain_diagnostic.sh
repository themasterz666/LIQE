#!/usr/bin/env bash
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8

python scripts/phase8_prompt_domain_diagnostic.py \
  --device cuda --batch-size 16 --num-workers 4
