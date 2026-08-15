"""Read-only evaluation of an explicit C0B checkpoint on a fixed holdout."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn.functional as F

from CalibratedLIQE import CalibratedLIQE
from ImageDataset_DQA import set_calibration_dataset
from local_artifact_calibrator import PromptInitializedCosineCalibrator
from train_hetero_dqa import environment_record, sha256, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Evaluate one explicit C0B checkpoint on its fixed train-only holdout.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--liqe-ckpt', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args(argv)


def set_determinism(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _metrics(raw, calibrated, labels):
    report = {}
    target = labels.flatten()
    for name, logits in (('raw', raw), ('calibrated', calibrated)):
        logits = logits.flatten(0, 1)
        prediction = logits.argmax(-1)
        confusion = torch.zeros(7, 7, dtype=torch.long)
        for truth, guess in zip(target, prediction):
            confusion[truth, guess] += 1
        per_class = []
        for class_index in range(7):
            mask = target == class_index
            per_class.append(float((prediction[mask] == class_index).float().mean()))
        report[name] = {
            'macro_accuracy': float(np.mean(per_class)),
            'per_class_accuracy': per_class,
            'confusion_matrix': confusion.tolist(),
            'ce': float(F.cross_entropy(logits, target)),
            'abs_mean': float(logits.abs().mean()),
            'abs_max': float(logits.abs().max()),
        }
    report['macro_accuracy_gain'] = (
        report['calibrated']['macro_accuracy'] - report['raw']['macro_accuracy'])
    report['mean_abs_logit_change_ratio'] = float(
        (calibrated - raw).abs().mean() / raw.abs().mean())
    report['top1_changed_count'] = int(
        (calibrated.argmax(-1) != raw.argmax(-1)).sum())
    report['top1_total'] = int(labels.numel())
    return report


def load_calibrator_checkpoint(calibrator, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model_state_dict')
    if not isinstance(state, dict):
        raise ValueError('C0B checkpoint has no model_state_dict')
    expected = set(calibrator.state_dict())
    actual = set(state)
    missing, unexpected = sorted(expected - actual), sorted(actual - expected)
    if missing or unexpected:
        raise RuntimeError(
            f'C0B checkpoint key mismatch: missing={missing}, unexpected={unexpected}')
    calibrator.load_state_dict(state, strict=True)
    return checkpoint, {
        'expected_keys': sorted(expected), 'checkpoint_keys': sorted(actual),
        'exact_key_match': True,
    }


def evaluate(args):
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    train_csv = Path(args.train_csv).resolve()
    if manifest['source_train_csv']['sha256'] != sha256(train_csv):
        raise RuntimeError('Train CSV SHA-256 does not match fixed manifest')
    set_determinism(int(manifest['seed']))
    device = torch.device(args.device if args.device.startswith('cuda') and
                          torch.cuda.is_available() else 'cpu')
    import pandas as pd
    frame = pd.read_csv(train_csv)
    mos_column = next(column for column in frame.columns if column.lower() == 'mos')
    loader = set_calibration_dataset(
        train_csv, args.image_root, float(frame[mos_column].min()),
        float(frame[mos_column].max()),
        content_ids=manifest['holdout']['content_ids'], grid_size=manifest['grid_size'],
        train=False, deterministic=True,
        instances_per_sample=manifest['fixed_holdout']['instances_per_clean_image'],
        fixed_holdout_records=manifest['fixed_holdout']['records'],
        batch_size=args.batch_size, num_workers=args.num_workers,
        seed=int(manifest['seed']), pin_memory=device.type == 'cuda')
    backbone = CalibratedLIQE(device, args.liqe_ckpt).to(device)
    backbone.freeze_for_c0()
    if device.type == 'cuda':
        backbone.float()
    calibrator = PromptInitializedCosineCalibrator(
        backbone.artifact_text_features).to(device)
    checkpoint, key_audit = load_calibrator_checkpoint(calibrator, args.checkpoint)
    backbone.eval(); calibrator.eval()
    raw_logits, calibrated_logits, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            features, raw, _, _ = backbone.local_artifact_outputs(
                batch['local_views'].to(device))
            raw_logits.append(raw.cpu())
            calibrated_logits.append(calibrator(features).cpu())
            labels.append(batch['artifact_label'].cpu())
    raw = torch.cat(raw_logits)
    calibrated = torch.cat(calibrated_logits)
    target = torch.cat(labels)
    report = {
        'stage': 'c0b_fixed_holdout_evaluation',
        'test_accessed': False,
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_sha256': sha256(args.checkpoint),
        'checkpoint_epoch': int(checkpoint['epoch']),
        'state_dict_key_audit': key_audit,
        'manifest': str(manifest_path),
        'manifest_sha256': sha256(manifest_path),
        'evaluator': str(Path(__file__).resolve()),
        'evaluator_sha256': sha256(__file__),
        'fixed_holdout_local_classification_instances': int(target.numel()),
        'fixed_holdout_label_counts': torch.bincount(target.flatten(), minlength=7).tolist(),
        'metrics': _metrics(raw, calibrated, target),
        'temperature': float(calibrator.temperature().detach()),
        'prototype_delta_l2': float((
            F.normalize(calibrator.prototypes.detach().cpu(), dim=-1) -
            F.normalize(backbone.artifact_text_features.detach().cpu(), dim=-1)).norm()),
        'bias_delta_l2': float(calibrator.bias.detach().cpu().norm()),
        'calibrator_parameter_count': int(sum(p.numel() for p in calibrator.parameters())),
        'environment': environment_record(device),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


def main(argv=None):
    args = parse_args(argv)
    report = evaluate(args)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
