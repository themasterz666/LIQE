#!/usr/bin/env python
"""Prepare deterministic Phase 11 H0/H1 manifests from train CSVs only."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from HeteroLIQE import GLHRAB1, MeanPromptDQA
from epoch_order_sampler import EpochShuffleBatchSampler, manifest_sha256
from train_hetero_dqa import sha256, write_json

DATASETS = {
    'DHQ': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv',
    'SHRQ-Regular': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv',
    'SHRQ-Aerial': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv',
    'exBeDDE': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv',
    'IVCDehazing': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv',
}
OUT = ROOT / 'artifacts/phase11_glhra'


def state_hash(model):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            value.update(name.encode())
            value.update(parameter.detach().float().cpu().numpy().tobytes())
    return value.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for dataset, csv_path in DATASETS.items():
        frame = pd.read_csv(csv_path)
        sampler = EpochShuffleBatchSampler(len(frame), batch_size=8, seed=20)
        manifest = sampler.build_manifest(frame, epochs=12)
        payload = {'manifest': manifest, 'manifest_sha256': manifest_sha256(manifest)}
        path = OUT / f'{dataset}_data_order_manifest.json'
        write_json(path, payload)
        manifests[dataset] = {'path': str(path.resolve()), 'sha256': payload['manifest_sha256'],
                              'rows': len(frame), 'train_csv_sha256': sha256(csv_path)}
    h0 = MeanPromptDQA('cpu', 'general', ROOT / 'weights/LIQE.pt')
    h1 = GLHRAB1('cpu', ROOT / 'weights/LIQE.pt')
    h0.freeze_backbone(3)
    h1.freeze_backbone(3)
    descriptor_dim = h1.model.visual.output_dim * 3
    audit = {
        'git_commit': __import__('subprocess').check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'official_checkpoint': str((ROOT / 'weights/LIQE.pt').resolve()),
        'official_checkpoint_sha256': sha256(ROOT / 'weights/LIQE.pt'),
        'strict_checkpoint_expected': '302/302',
        'stages': {'h0': 'B1 mean patch joint logits + Huber', 'h1': 'H0 + GLHRA'},
        'glhra': {'rank': 8, 'feature_dim': h1.model.visual.output_dim,
                  'h_dim': descriptor_dim, 'w1': [descriptor_dim, 8],
                  'w2': [8, 1], 'w2_weight_abs_max': float(h1.adapter_w2.weight.detach().abs().max()),
                  'w2_bias_abs_max': float(h1.adapter_w2.bias.detach().abs().max()),
                  'parameter_count': sum(p.numel() for p in h1.adapter_norm.parameters()) + sum(p.numel() for p in h1.adapter_w1.parameters()) + sum(p.numel() for p in h1.adapter_w2.parameters()),
                  'h0_trainable_hash': state_hash(h0), 'h1_trainable_hash': state_hash(h1)},
        'manifests': manifests, 'train_accessed': True, 'val_accessed': False,
        'test_accessed': False, 'test_named_files': [], 'deep_model_trained': False,
        'optimizer_created': False, 'backward_called': False,
    }
    write_json(OUT / 'pre_audit.json', audit)
    print(json.dumps({'pre_audit': str((OUT / 'pre_audit.json').resolve()), 'test_accessed': False}, indent=2))


if __name__ == '__main__':
    main()
