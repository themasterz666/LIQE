#!/usr/bin/env python
"""One train-only H0/H1 batch smoke; never writes checkpoints or predictions."""
import argparse
import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from HeteroLIQE import GLHRAB1, MeanPromptDQA
from ImageDataset_DQA import set_dqa_dataset


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args(argv)
    torch.manual_seed(20)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device('cpu' if args.device.startswith('cuda') and not torch.cuda.is_available() else args.device)
    import pandas as pd
    frame = pd.read_csv(args.train_csv)
    lo, hi = float(frame.mos.min()), float(frame.mos.max())
    loader = set_dqa_dataset(args.train_csv, args.image_root, lo, hi, grid_size=2,
                             train=False, heterogeneous=False, batch_size=args.batch_size,
                             num_workers=0, seed=20)
    batch = next(iter(loader))
    h0, h1 = MeanPromptDQA(device, 'general', ROOT / 'weights/LIQE.pt'), GLHRAB1(device, ROOT / 'weights/LIQE.pt')
    h0.freeze_backbone(3); h1.freeze_backbone(3)
    h0, h1 = h0.to(device).float(), h1.to(device).float()
    images, coords, target = batch['I'].to(device), batch['coords'].to(device), batch['mos'].to(device)
    h0.eval(); h1.eval()
    with torch.no_grad():
        initial = (h1(images, coords)['quality'] - h0(images, coords)['quality']).abs().max().item()
    h1.train()
    optimizer = torch.optim.AdamW([p for p in h1.parameters() if p.requires_grad], lr=1e-6, weight_decay=1e-3)
    optimizer.zero_grad(set_to_none=True)
    output = h1(images, coords)
    loss = F.smooth_l1_loss(output['quality'], target)
    loss.backward()
    grad = h1.adapter_w2.weight.grad
    optimizer.step()
    with torch.no_grad():
        delta_after = h1(images, coords)['delta'].abs().max().item()
    print(json.dumps({'device': str(device), 'I_shape': list(images.shape), 'coords_shape': list(coords.shape),
                      'loss': float(loss.detach()), 'initial_max_abs_h1_minus_h0': initial,
                      'w2_grad_finite': bool(torch.isfinite(grad).all()), 'w2_grad_abs_max': float(grad.abs().max()),
                      'delta_abs_max_after_step': delta_after, 'image_presentations': int(len(target)),
                      'optimizer_steps': 1, 'test_accessed': False, 'checkpoint_written': False,
                      'prediction_written': False,
                      'deterministic_algorithms': bool(torch.are_deterministic_algorithms_enabled()),
                      'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
                      'cuda_available': bool(torch.cuda.is_available())}, indent=2))


if __name__ == '__main__':
    main()
