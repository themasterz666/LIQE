#!/usr/bin/env python
"""One real train-batch A1/A2R equivalence and backward smoke, no file writes."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from HeteroLIQE import A2RLIQE, MeanPromptDQA
from ImageDataset_DQA import set_dqa_dataset
from train_hetero_dqa import configure_amp, optimizer_for


def resolve_device(requested):
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not visible; pass --device cpu only for CPU smoke')
    return torch.device(requested)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--grid-size', choices=(2, 3), type=int, default=2)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    device = resolve_device(args.device)
    train = pd.read_csv(args.train_csv)
    mos_column = next(
        column for column in train.columns if column.lower() == 'mos')
    loader = set_dqa_dataset(
        args.train_csv, args.image_root,
        float(train[mos_column].min()), float(train[mos_column].max()),
        grid_size=args.grid_size, train=True, heterogeneous=False,
        batch_size=args.batch_size, num_workers=0, seed=20,
        pin_memory=device.type == 'cuda')
    batch = next(iter(loader))
    images = batch['I'].to(device)
    coords = batch['coords'].to(device)
    target = batch['mos'].to(device)

    a1 = MeanPromptDQA(device, 'dehaze', args.checkpoint).to(device).eval()
    a2r = A2RLIQE(device, args.checkpoint).to(device).eval()
    with torch.no_grad():
        a1_logits = a1(images, coords)['joint_logits']
        a2r_initial = a2r(images, coords)
    max_difference = float(
        (a1_logits - a2r_initial['joint_logits']).abs().max())
    delta_max = float(a2r_initial['delta_logits'].abs().max())
    if max_difference > 1e-6 or delta_max != 0.0:
        raise RuntimeError(
            f'Initial A1/A2R equivalence failed: max_diff={max_difference}, '
            f'delta_max={delta_max}')
    del a1

    a2r.train()
    a2r.freeze_backbone(last_n_blocks=3)
    if device.type == 'cuda':
        a2r.float()
    optimizer = optimizer_for(
        a2r, SimpleNamespace(lr_backbone=1e-6, lr_head=1e-4))
    scaler, precision = configure_amp(a2r, device, requested_amp=True)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    with torch.amp.autocast(
            device_type=device.type, enabled=precision['autocast_enabled']):
        output = a2r(images, coords)
        loss = F.smooth_l1_loss(output['quality'], target)
    scaler.scale(loss).backward()
    final_layer = a2r.residual_aggregator.delta_head[-1]
    delta_gradient = final_layer.weight.grad
    scaler.step(optimizer)
    scaler.update()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    report = {
        'device': str(device),
        'batch_shapes': {
            'I': list(images.shape),
            'coords': list(coords.shape),
            'mos': list(target.shape),
        },
        'a1_a2r_initial_max_abs_difference': max_difference,
        'delta_logits_initial_max_abs': delta_max,
        'loss': float(loss.detach()),
        'loss_finite': bool(torch.isfinite(loss)),
        'delta_head_gradient_present': delta_gradient is not None,
        'delta_head_gradient_finite': bool(
            torch.isfinite(delta_gradient).all()),
        'delta_head_gradient_abs_sum': float(delta_gradient.abs().sum()),
        'optimizer_step_completed': True,
        'elapsed_seconds': time.perf_counter() - started,
        'precision': precision,
        'checkpoint_written': False,
        'predictions_written': False,
        'test_accessed': False,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
