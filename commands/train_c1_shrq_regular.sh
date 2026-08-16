#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train_lac_src.py \
  --stage c1 \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --seed 20 --grid-size 2 --batch-size 8 --epochs 12 \
  --num-workers 4 --liqe-ckpt weights/LIQE.pt \
  --c0b-checkpoint outputs/phase5_calibrated/c0b_deterministic/formal_seed20/SHRQ-Regular/best.pt \
  --c0b-audit artifacts/phase5_calibrated/c0b_deterministic/best_checkpoint_audit.json \
  --c0b-manifest artifacts/phase5_calibrated/c0b_deterministic/manifest.json \
  --normalization artifacts/shrq_regular_normalization.json \
  --lr-backbone 1e-6 --lr-calibrator 1e-5 --lr-temperature 1e-5 \
  --ce-weight 0.02 --stats-weight 0.001 --rank-weight 0 --relation-weight 0 \
  --output-root outputs/phase5_calibrated --device cuda --amp \
  --test-after-selection false
