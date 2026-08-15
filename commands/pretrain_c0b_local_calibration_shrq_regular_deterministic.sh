#!/usr/bin/env bash
set -euo pipefail

# Set before Python creates a CUDA context; required by strict deterministic CuBLAS.
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train_c0b.py \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --liqe-ckpt weights/LIQE.pt \
  --seed 20 --batch-size 8 --epochs 20 --num-workers 4 --device cuda \
  --output-dir outputs/phase5_calibrated/c0b_deterministic/formal_seed20/SHRQ-Regular \
  --manifest-output artifacts/phase5_calibrated/c0b_deterministic/manifest.json \
  --frozen-split-audit artifacts/shrq_regular_split_audit.json \
  --test-after-selection false

python evaluate_c0b_calibration.py \
  --checkpoint outputs/phase5_calibrated/c0b_deterministic/formal_seed20/SHRQ-Regular/best.pt \
  --manifest artifacts/phase5_calibrated/c0b_deterministic/manifest.json \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --liqe-ckpt weights/LIQE.pt --batch-size 8 --num-workers 4 --device cuda \
  --output artifacts/phase5_calibrated/c0b_deterministic/best_checkpoint_audit.json
