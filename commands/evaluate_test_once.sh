#!/usr/bin/env bash
set -euo pipefail

BEST_CHECKPOINT="${1:?Usage: commands/evaluate_test_once.sh /path/to/frozen/best.pt}"

# Run exactly once after A1/A2 architecture and all hyperparameters are frozen.
python train_hetero_dqa.py \
  --test-after-selection true \
  --best-checkpoint "$BEST_CHECKPOINT" \
  --test-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_test.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --grid-size 2 --batch-size 8 --num-workers 4 --device cuda --amp
