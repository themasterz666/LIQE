#!/usr/bin/env bash
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train_pairrank_a1.py \
  --stage p0_grouped_huber \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --seed 20 --grid-size 2 --batch-size 8 \
  --epochs 12 --num-workers 4 --liqe-ckpt weights/LIQE.pt \
  --lr-backbone 1e-6 --weight-decay 1e-3 --rank-weight 0 \
  --rank-temperature 0.10 --rank-min-gap 0.05 \
  --run-name formal_seed20 --output-root outputs/phase6_pairrank \
  --artifact-root artifacts/phase6_pairrank \
  --device cuda --amp --test-after-selection false
