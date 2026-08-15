#!/usr/bin/env bash
set -euo pipefail

python train_lac_src.py \
  --stage c0 \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --seed 20 --grid-size 2 --batch-size 8 --epochs 5 \
  --num-workers 4 --liqe-ckpt weights/LIQE.pt --device cuda --amp \
  --test-after-selection false
