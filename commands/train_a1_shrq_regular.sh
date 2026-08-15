#!/usr/bin/env bash
set -euo pipefail

python train_hetero_dqa.py \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --stage a1 --seed 20 \
  --run-name formal_seed20 --output-root outputs/formal_selection \
  --grid-size 2 --batch-size 8 --epochs 12 --num-workers 4 \
  --liqe-ckpt weights/LIQE.pt --device cuda --amp \
  --test-after-selection false
