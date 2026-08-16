#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train_lac_src.py \
  --stage c2 \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --seed 20 --grid-size 2 --batch-size 8 --epochs 12 \
  --num-workers 4 --liqe-ckpt weights/LIQE.pt \
  --c0b-checkpoint outputs/phase5_calibrated/c0b_deterministic/formal_seed20/SHRQ-Regular/best.pt \
  --c0b-audit artifacts/phase5_calibrated/c0b_deterministic/best_checkpoint_audit.json \
  --c0b-manifest artifacts/phase5_calibrated/c0b_deterministic/manifest.json \
  --normalization artifacts/shrq_regular_normalization.json \
  --lr-backbone 1e-6 --lr-calibrator 1e-5 --lr-temperature 1e-5 --lr-stats 1e-4 \
  --ce-weight 0.02 --stats-weight 0.001 --rank-weight 0 --relation-weight 0 \
  --output-root outputs/phase5_calibrated --device cuda --amp \
  --test-after-selection false

python scripts/paired_val_bootstrap.py \
  --a1-csv outputs/phase5_calibrated/c1/formal_seed20/seed_20/SHRQ-Regular/val_predictions_best.csv \
  --a2r-csv outputs/phase5_calibrated/c2/formal_seed20/seed_20/SHRQ-Regular/val_predictions_best.csv \
  --left-label C1 --right-label C2 --seed 20 --samples 10000 \
  --output artifacts/phase5_calibrated/phase5c_paired_val_bootstrap.json
