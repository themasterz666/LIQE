#!/usr/bin/env bash
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train_pairrank_a1.py \
  --stage c3_pairrank_a1 \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --seed 20 --grid-size 2 --batch-size 8 \
  --epochs 12 --num-workers 4 --liqe-ckpt weights/LIQE.pt \
  --lr-backbone 1e-6 --weight-decay 1e-3 --rank-weight 0.01 \
  --rank-temperature 0.10 --rank-min-gap 0.05 \
  --run-name formal_seed20 --output-root outputs/phase6_pairrank \
  --artifact-root artifacts/phase6_pairrank \
  --expected-sampler-manifest artifacts/phase6_pairrank/p0_grouped_huber_sampler_manifest.json \
  --device cuda --amp --test-after-selection false

P0_RUN=outputs/phase6_pairrank/p0_grouped_huber/formal_seed20/seed_20/SHRQ-Regular
C3_RUN=outputs/phase6_pairrank/c3_pairrank_a1/formal_seed20/seed_20/SHRQ-Regular

python scripts/paired_val_bootstrap.py \
  --a1-csv "$P0_RUN/val_predictions_best.csv" \
  --a2r-csv "$C3_RUN/val_predictions_best.csv" \
  --left-label P0 --right-label C3 --samples 10000 --seed 20 \
  --output artifacts/phase6_pairrank/paired_val_bootstrap.json

python scripts/finalize_phase6_pairrank.py \
  --p0-result artifacts/phase6_pairrank/p0_result.json \
  --c3-result artifacts/phase6_pairrank/c3_result.json \
  --bootstrap artifacts/phase6_pairrank/paired_val_bootstrap.json \
  --selection-output-root outputs/phase6_pairrank \
  --output artifacts/phase6_pairrank/protocol_audit.json
