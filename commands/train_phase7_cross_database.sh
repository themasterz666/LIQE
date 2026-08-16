#!/usr/bin/env bash
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8

run_pair() {
  local dataset="$1"
  local train_csv="$2"
  local val_csv="$3"
  local image_root="$4"
  local manifest="artifacts/phase7_cross_database/${dataset}/data_order_manifest.json"

  python train_cross_database.py \
    --stage b1 --train-csv "$train_csv" --val-csv "$val_csv" \
    --image-root "$image_root" --dataset "$dataset" \
    --manifest-reference "$manifest" --liqe-ckpt weights/LIQE.pt \
    --seed 20 --grid-size 2 --batch-size 8 --epochs 12 --num-workers 4 \
    --lr-backbone 1e-6 --weight-decay 1e-3 \
    --output-root outputs/phase7_cross_database \
    --artifact-root artifacts/phase7_cross_database \
    --run-name formal_seed20 --device cuda --amp \
    --test-after-selection false

  python train_cross_database.py \
    --stage a1 --train-csv "$train_csv" --val-csv "$val_csv" \
    --image-root "$image_root" --dataset "$dataset" \
    --manifest-reference "$manifest" --liqe-ckpt weights/LIQE.pt \
    --seed 20 --grid-size 2 --batch-size 8 --epochs 12 --num-workers 4 \
    --lr-backbone 1e-6 --weight-decay 1e-3 \
    --output-root outputs/phase7_cross_database \
    --artifact-root artifacts/phase7_cross_database \
    --run-name formal_seed20 --device cuda --amp \
    --test-after-selection false
}

run_pair DHQ \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_val.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ

run_pair SHRQ-Aerial \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_val.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial

run_pair exBeDDE \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_val.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE

run_pair IVCDehazing \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_val.csv \
  /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing

python scripts/finalize_phase7_cross_database.py --samples 10000 --seed 20
