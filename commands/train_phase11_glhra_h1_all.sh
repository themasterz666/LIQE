#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate shd_clip_dqa
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/prepare_phase11_glhra.py
for dataset in DHQ SHRQ-Regular SHRQ-Aerial exBeDDE IVCDehazing; do
  case "$dataset" in
    DHQ) csv=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq; root=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ;;
    SHRQ-Regular) csv=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular; root=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular;;
    SHRQ-Aerial) csv=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial; root=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial;;
    exBeDDE) csv=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde; root=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE;;
    IVCDehazing) csv=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing; root=/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing;;
  esac
  python train_cross_database.py --stage h1 --train-csv "$csv"_train.csv --val-csv "$csv"_val.csv --image-root "$root" --dataset "$dataset" --manifest-reference "artifacts/phase11_glhra/$dataset"_data_order_manifest.json --liqe-ckpt weights/LIQE.pt --seed 20 --grid-size 2 --batch-size 8 --epochs 12 --num-workers 4 --lr-backbone 1e-6 --weight-decay 1e-3 --output-root outputs/phase11_glhra --artifact-root artifacts/phase11_glhra --run-name formal_seed20 --device cuda --amp --test-after-selection false
done
