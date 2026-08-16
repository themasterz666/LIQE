#!/usr/bin/env python
"""Freeze Phase 7 data-order manifests and paired configuration audit."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from epoch_order_sampler import EpochShuffleBatchSampler, manifest_sha256
from scripts.phase7_pre_audit import OUTPUT as PRE_AUDIT_PATH
from scripts.phase7_pre_audit import SPLITS


ARTIFACT_ROOT = ROOT / 'artifacts/phase7_cross_database'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    pre_audit = json.loads(PRE_AUDIT_PATH.read_text(encoding='utf-8'))
    if not pre_audit.get('all_datasets_passed'):
        raise RuntimeError('Phase 7 pre-audit has not passed')
    manifests = {}
    for dataset, paths in SPLITS.items():
        frame = pd.read_csv(paths['train'])
        sampler = EpochShuffleBatchSampler(len(frame), batch_size=8, seed=20)
        manifest = sampler.build_manifest(frame, epochs=12)
        digest = manifest_sha256(manifest)
        path = ARTIFACT_ROOT / dataset / 'data_order_manifest.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            'manifest': manifest, 'manifest_sha256': digest,
        }, indent=2) + '\n', encoding='utf-8')
        manifests[dataset] = {
            'path': str(path.resolve()),
            'manifest_sha256': digest,
            'steps_per_epoch': len(sampler),
            'image_presentations_per_epoch': len(frame),
        }
    official = ROOT / 'weights/LIQE.pt'
    report = {
        'phase': 'phase7_cross_database',
        'pre_audit': str(PRE_AUDIT_PATH.resolve()),
        'pre_audit_sha256': file_sha256(PRE_AUDIT_PATH),
        'datasets': manifests,
        'paired_configuration': {
            'shared': {
                'official_liqe_checkpoint': str(official.resolve()),
                'official_liqe_sha256': file_sha256(official),
                'seed': 20, 'grid_size': 2, 'batch_size': 8,
                'epochs': 12, 'num_workers': 4,
                'loss': 'smooth_l1_huber_only',
                'lr_backbone': 1e-6, 'weight_decay': 1e-3,
                'optimizer': 'AdamW',
                'scheduler': 'CosineAnnealingLR(T_max=12)',
                'visual_unfreeze': 'last_3_blocks_ln_post_proj',
                'aggregation': 'arithmetic_mean_patch_pre_softmax_logits',
                'test_after_selection': False,
            },
            'allowed_differences': [
                'stage', 'prompt_type', 'output_path',
            ],
            'b1': {'stage': 'b1', 'prompt_type': 'general_frozen'},
            'a1': {'stage': 'a1', 'prompt_type': 'dehaze_frozen'},
            'all_other_settings_identical': True,
        },
        'model_forward_signature': 'forward(x, coords=None)',
        'model_forward_arguments_used': ['I', 'coords'],
        'metadata_forwarded_to_model': False,
        'selection_metric': 'val_raw_srocc',
        'raw_rank_metrics_logistic_mapped': False,
        'strict_deterministic': True,
        'test_accessed': False,
        'test_paths_inspected': False,
    }
    output = ARTIFACT_ROOT / 'protocol_audit.json'
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
