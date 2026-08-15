#!/usr/bin/env bash
set -euo pipefail

python scripts/grid3_train_smoke.py \
  --stage a2r --checkpoint weights/LIQE.pt \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --batch-size 8 --device cuda

python train_hetero_dqa.py \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --stage a2r --seed 20 \
  --run-name formal_seed20 --output-root outputs/formal_selection/a2r_grid3 \
  --grid-size 3 --batch-size 8 --epochs 12 --num-workers 4 \
  --liqe-ckpt weights/LIQE.pt --lr-backbone 1e-6 --lr-head 1e-4 \
  --rank-weight 0 --local-weight 0 --relation-weight 0 \
  --device cuda --amp --test-after-selection false

python scripts/phase4_grid3_result.py \
  --run-dir outputs/formal_selection/a2r_grid3/a2r/formal_seed20/seed_20/SHRQ-Regular \
  --command 'bash commands/train_a2r_shrq_regular_grid3.sh' \
  --output artifacts/phase4_grid3/a2r_grid3_result.json

python scripts/paired_val_bootstrap.py \
  --a1-csv outputs/formal_selection/a1_grid3/a1/formal_seed20/seed_20/SHRQ-Regular/val_predictions_best.csv \
  --a2r-csv outputs/formal_selection/a2r_grid3/a2r/formal_seed20/seed_20/SHRQ-Regular/val_predictions_best.csv \
  --output artifacts/phase4_grid3/paired_val_bootstrap.json \
  --seed 20 --samples 10000
