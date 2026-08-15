#!/usr/bin/env bash
set -euo pipefail

python train_lac_src.py \
  --stage c2 \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --seed 20 --grid-size 2 --batch-size 8 --epochs 12 \
  --num-workers 4 --liqe-ckpt weights/LIQE.pt \
  --c0-ckpt outputs/phase5_calibrated/c0/formal_seed20/SHRQ-Regular/best.pt \
  --c0-report artifacts/phase5_calibrated/c0_calibration_report.json \
  --ce-weight 0.02 --stats-weight 0.001 --device cuda --amp \
  --test-after-selection false

python scripts/paired_val_bootstrap.py \
  --a1-csv outputs/phase5_calibrated/c1/formal_seed20/SHRQ-Regular/val_predictions_best.csv \
  --a2r-csv outputs/phase5_calibrated/c2/formal_seed20/SHRQ-Regular/val_predictions_best.csv \
  --left-label C1 --right-label C2 \
  --output artifacts/phase5_calibrated/c1_c2_paired_bootstrap.json \
  --seed 20 --samples 10000
