# Test-Exposed CPU Smoke Protocol

## Status

- Host: `wit-5080` Codex sandbox
- Device: CPU (`torch.cuda.is_available() == False`)
- Dataset: SHRQ-Regular fixed train/val/test CSVs
- Seed: 20 for B1/A1/A2
- Grid: 2 (`1` global + `2x2` local views)
- Batch size: 8
- Epochs: 1
- Workers: 0
- AMP: disabled
- Initialization: official LIQE checkpoint
- Test status: exposed; engineering smoke only

Every run used train/val/test counts `288/32/40`. Because test was evaluated for
all variants, neither validation nor test differences in this directory may be
used to select B1, A1, A2, prompts, aggregation, or other hyperparameters.

## B0 Command

```bash
python evaluate_dqa.py \
  --checkpoint weights/LIQE.pt \
  --csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_test.csv \
  --normalization artifacts/shrq_regular_normalization.json \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --stage b1 --grid-size 3 --batch-size 8 --num-workers 0 \
  --device cpu --split test \
  --output-dir outputs/b0_official_liqe/SHRQ-Regular
```

## B1/A1/A2 Command Template

The command below was run once for each `STAGE` in `b1`, `a1`, and `a2`:

```bash
python train_hetero_dqa.py \
  --train-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv \
  --val-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv \
  --test-csv /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_test.csv \
  --image-root /home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular \
  --dataset SHRQ-Regular --stage STAGE --seed 20 \
  --run-name smoke_1ep --output-root outputs/first_round \
  --grid-size 2 --batch-size 8 --epochs 1 --num-workers 0 \
  --liqe-ckpt weights/LIQE.pt --device cpu --no-amp
```

The A2 resume check additionally used:

```bash
--resume outputs/first_round/a2/smoke_1ep/seed_20/SHRQ-Regular/last.pt
```

It restored epoch, optimizer, scheduler, and best validation SROCC, performed no
additional training epoch, and reproduced the same test metrics.

## Metrics

| Run | Val raw SROCC | Test raw SROCC | Test raw KROCC | Test raw PLCC | Test raw RMSE | Logistic PLCC | Logistic RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 official LIQE | N/A | 0.2433395872 | 0.1717948718 | 0.3625367423 | 16.2205937621 | 0.5084856105 | 11.1485906876 |
| B1 | 0.8145161290 | 0.4249530957 | 0.3128205128 | 0.5400588491 | 10.9730593252 | 0.5816477490 | 10.5319116097 |
| A1 | 0.8438416422 | 0.3909943715 | 0.2666666667 | 0.5721088175 | 10.7112689860 | 0.6288842916 | 10.0665592288 |
| A2 | 0.7694281525 | 0.7776735460 | 0.5769230769 | 0.8656701109 | 7.9472978135 | 0.8656701109 | 7.9472978135 |

A2 five-parameter logistic fitting did not converge and used the documented raw
prediction fallback. Raw rank metrics were not computed from logistic-mapped
predictions.
