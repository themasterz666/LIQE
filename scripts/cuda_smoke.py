#!/usr/bin/env python
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torchvision

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DQA_Loss import HeteroDQALoss
from HeteroLIQE import HeteroLIQE
from ImageDataset_DQA import set_dqa_dataset


def tensor_shapes(output):
    return {
        key: list(value.shape) for key, value in output.items()
        if torch.is_tensor(value)}


def all_finite(tensors):
    return all(
        bool(torch.isfinite(value).all())
        for value in tensors if value is not None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--grid-size', type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is not visible in this terminal. Run this script only in '
            'the VS Code integrated terminal with a visible GPU.')

    torch.manual_seed(20)
    torch.cuda.manual_seed_all(20)
    device = torch.device('cuda')
    properties = torch.cuda.get_device_properties(device)
    train_frame = pd.read_csv(args.train_csv)
    mos_column = next(
        column for column in train_frame.columns if column.lower() == 'mos')
    mos_min = float(train_frame[mos_column].min())
    mos_max = float(train_frame[mos_column].max())
    loader = set_dqa_dataset(
        args.train_csv, args.image_root, mos_min, mos_max,
        grid_size=args.grid_size, train=True, heterogeneous=False,
        batch_size=args.batch_size, num_workers=0, seed=20,
        pin_memory=True)
    batch = next(iter(loader))

    model = HeteroLIQE(device, args.checkpoint).to(device)
    model.freeze_backbone(last_n_blocks=3)
    model.train()
    parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-6, weight_decay=1e-3)
    criterion = HeteroDQALoss()

    images = batch['I'].to(device, non_blocking=True)
    coords = batch['coords'].to(device, non_blocking=True)
    target = batch['mos'].to(device, non_blocking=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)
    output = model(images, coords)
    loss, loss_items = criterion(output, target)
    loss.backward()
    gradients = [
        parameter.grad for parameter in parameters
        if parameter.grad is not None]
    optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    report = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'torch_cuda': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(device),
        'gpu_total_memory_bytes': int(properties.total_memory),
        'batch': {
            'I': list(images.shape),
            'coords': list(coords.shape),
            'mos': list(target.shape),
        },
        'outputs': tensor_shapes(output),
        'losses': {
            key: float(value) for key, value in loss_items.items()},
        'elapsed_seconds': elapsed,
        'max_allocated_bytes': int(
            torch.cuda.max_memory_allocated(device)),
        'max_reserved_bytes': int(
            torch.cuda.max_memory_reserved(device)),
        'forward_outputs_finite': all_finite(output.values()),
        'loss_finite': bool(torch.isfinite(loss)),
        'gradients_present': bool(gradients),
        'gradients_finite': all_finite(gradients),
        'optimizer_step_completed': True,
        'checkpoint_written': False,
        'predictions_written': False,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
