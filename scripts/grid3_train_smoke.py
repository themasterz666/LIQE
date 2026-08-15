#!/usr/bin/env python
"""One train-batch GPU smoke for the matched A1/A2R grid-3 runs."""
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


def make_model(stage, device, checkpoint):
    if stage == 'a1':
        return MeanPromptDQA(device, 'dehaze', checkpoint)
    return A2RLIQE(device, checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('a1', 'a2r'), required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not visible; GPU grid-3 smoke cannot run')
    device = torch.device(args.device)
    train = pd.read_csv(args.train_csv)
    mos_column = next(
        column for column in train.columns if column.lower() == 'mos')
    loader = set_dqa_dataset(
        args.train_csv, args.image_root,
        float(train[mos_column].min()), float(train[mos_column].max()),
        grid_size=3, train=True, heterogeneous=False,
        batch_size=args.batch_size, num_workers=0, seed=20,
        pin_memory=device.type == 'cuda')
    batch = next(iter(loader))
    images, coords, target = (
        batch['I'].to(device), batch['coords'].to(device),
        batch['mos'].to(device))
    if tuple(images.shape[1:]) != (10, 3, 224, 224):
        raise RuntimeError(f'Unexpected grid-3 I shape: {tuple(images.shape)}')
    if tuple(coords.shape[1:]) != (10, 2):
        raise RuntimeError(f'Unexpected grid-3 coords shape: {tuple(coords.shape)}')

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    try:
        model = make_model(args.stage, device, args.checkpoint).to(device)
        equivalence = None
        delta_max = None
        if args.stage == 'a2r':
            reference = MeanPromptDQA(
                device, 'dehaze', args.checkpoint).to(device).eval()
            model.eval()
            with torch.no_grad():
                reference_logits = reference(images, coords)['joint_logits']
                initial = model(images, coords)
            equivalence = float(
                (initial['joint_logits'] - reference_logits).abs().max())
            delta_max = float(initial['delta_logits'].abs().max())
            if equivalence > 1e-6 or delta_max != 0.0:
                raise RuntimeError(
                    f'A2R grid-3 initialization mismatch: {equivalence}, '
                    f'delta={delta_max}')
            del reference

        model.train()
        model.freeze_backbone(last_n_blocks=3)
        if device.type == 'cuda':
            model.float()
        optimizer = optimizer_for(
            model, SimpleNamespace(lr_backbone=1e-6, lr_head=1e-4))
        scaler, precision = configure_amp(model, device, requested_amp=True)
        optimizer.zero_grad(set_to_none=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.amp.autocast(
                device_type=device.type, enabled=precision['autocast_enabled']):
            output = model(images, coords)
            loss = F.smooth_l1_loss(output['quality'], target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        report = {
            'stage': args.stage,
            'device': str(device),
            'I_shape': list(images.shape),
            'coords_shape': list(coords.shape),
            'loss': float(loss.detach()),
            'loss_finite': bool(torch.isfinite(loss)),
            'a2r_initial_max_abs_difference': equivalence,
            'a2r_delta_logits_initial_max_abs': delta_max,
            'precision': precision,
            'optimizer_step_completed': True,
            'elapsed_seconds': time.perf_counter() - started,
            'max_allocated_bytes': (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == 'cuda' else None),
            'max_reserved_bytes': (
                int(torch.cuda.max_memory_reserved(device))
                if device.type == 'cuda' else None),
            'test_accessed': False,
            'checkpoint_written': False,
            'predictions_written': False,
        }
        print(json.dumps(report, indent=2, allow_nan=False))
    except RuntimeError as error:
        if 'out of memory' in str(error).lower():
            report = {
                'stage': args.stage,
                'oom': True,
                'batch_size': args.batch_size,
                'I_shape': list(images.shape),
                'coords_shape': list(coords.shape),
                'max_allocated_bytes': int(
                    torch.cuda.max_memory_allocated(device)),
                'max_reserved_bytes': int(
                    torch.cuda.max_memory_reserved(device)),
                'error': str(error),
                'test_accessed': False,
            }
            print(json.dumps(report, indent=2))
        raise


if __name__ == '__main__':
    main()
