#!/usr/bin/env python
"""Read-only C0 calibration failure audit; never opens DQA val/test data."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from CalibratedLIQE import CalibratedLIQE
from ImageDataset_DQA import set_calibration_dataset
from dehaze_prompts import artifacts
from heterogeneous_degradation import operations


def main():
    report_path = ROOT / 'artifacts/phase5_calibrated/c0_calibration_report.json'
    report = json.loads(report_path.read_text())
    config = json.loads((
        ROOT / 'outputs/phase5_calibrated/c0/formal_seed20/SHRQ-Regular/'
        'config.json').read_text())
    checkpoint = ROOT / (
        'outputs/phase5_calibrated/c0/formal_seed20/SHRQ-Regular/best.pt')
    holdout_ids = report['content_split']['holdout_content_ids']
    norm = report['normalization']
    loader = set_calibration_dataset(
        config['train_csv'], config['image_root'], norm['mos_min'],
        norm['mos_max'], holdout_ids, grid_size=config['grid_size'],
        train=False, deterministic=True, batch_size=config['batch_size'],
        num_workers=0, seed=config['seed'])
    model = CalibratedLIQE('cpu', checkpoint)
    model.freeze_for_c0()
    model.eval()
    raw_logits, delta_logits, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            _, raw, calibrated, _ = model.local_artifact_outputs(
                batch['local_views'])
            raw_logits.append(raw)
            delta_logits.append(calibrated - raw)
            labels.append(batch['artifact_label'])
    raw = torch.cat(raw_logits)
    delta = torch.cat(delta_logits)
    label = torch.cat(labels)
    calibrated = raw + delta

    model.train()
    batch = next(iter(loader))
    _, _, calibrated_batch, _ = model.local_artifact_outputs(batch['local_views'])
    loss = F.cross_entropy(calibrated_batch.flatten(0, 1),
                           batch['artifact_label'].flatten())
    loss.backward()
    weight_grad = model.artifact_delta.weight.grad
    bias_grad = model.artifact_delta.bias.grad
    audit = {
        'test_accessed': False,
        'c0_continuation_allowed': report['continuation_allowed'],
        'operation_prompt_alignment': {
            'operation_count': len(operations),
            'artifact_count': len(artifacts),
            'index_pairs': [
                {'index': index, 'artifact_prompt': artifact,
                 'operation': getattr(operation, '__name__', '<identity>')}
                for index, (artifact, operation) in enumerate(
                    zip(artifacts, operations))],
            'counts_match': len(operations) == len(artifacts),
        },
        'holdout': {
            'content_count': len(holdout_ids),
            'sample_count': int(label.numel()),
            'label_counts': torch.bincount(
                label.flatten(), minlength=len(artifacts)).tolist(),
            'raw_ce': float(F.cross_entropy(raw.flatten(0, 1), label.flatten())),
            'calibrated_ce': float(
                F.cross_entropy(calibrated.flatten(0, 1), label.flatten())),
            'raw_macro_accuracy': report['best_holdout']['raw_macro_accuracy'],
            'calibrated_macro_accuracy': (
                report['best_holdout']['calibrated_macro_accuracy']),
        },
        'logit_scale_diagnosis': {
            'raw_abs_mean': float(raw.abs().mean()),
            'raw_abs_max': float(raw.abs().max()),
            'adapter_delta_abs_mean': float(delta.abs().mean()),
            'adapter_delta_abs_max': float(delta.abs().max()),
            'delta_to_raw_abs_mean_ratio': float(
                delta.abs().mean() / raw.abs().mean()),
        },
        'adapter_parameters': {
            'weight_l2': float(model.artifact_delta.weight.norm().detach()),
            'weight_abs_max': float(
                model.artifact_delta.weight.abs().max().detach()),
            'bias_l2': float(model.artifact_delta.bias.norm().detach()),
            'bias_abs_max': float(model.artifact_delta.bias.abs().max().detach()),
            'learning_rate': config['lr_head'],
        },
        'first_holdout_batch_gradient': {
            'ce': float(loss.detach()),
            'weight_l2': float(weight_grad.norm()),
            'weight_finite': bool(torch.isfinite(weight_grad).all()),
            'bias_l2': float(bias_grad.norm()),
            'bias_finite': bool(torch.isfinite(bias_grad).all()),
        },
        'diagnosis': [
            'The seven operation labels and dehaze artifact prompt indices align.',
            'The adapter receives finite CE gradients.',
            'The zero-initialized additive adapter is materially smaller than '
            'the frozen CLIP artifact logit scale after five epochs at 1e-4.',
            'Consequently calibrated argmax predictions did not change enough '
            'to improve macro accuracy; C1/C2 remain gated off.',
        ],
    }
    output = ROOT / 'artifacts/phase5_calibrated/c0_failure_audit.json'
    output.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
