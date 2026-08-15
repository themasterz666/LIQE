#!/usr/bin/env bash
set -euo pipefail
python train_c0b.py --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular --liqe-ckpt weights/LIQE.pt --seed 20 --batch-size 8 --epochs 20 --num-workers 4 --device cuda --test-after-selection false
