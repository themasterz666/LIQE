"""Strictly deterministic, train-only C0B prototype-calibrator training."""

import argparse
import json
import os
import random
from pathlib import Path

# Must be set before importing torch / initializing CUDA.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn.functional as F

from CalibratedLIQE import CalibratedLIQE
from ImageDataset_DQA import build_calibration_manifest, set_calibration_dataset
from evaluate_c0b_calibration import _metrics
from local_artifact_calibrator import PromptInitializedCosineCalibrator
from train_hetero_dqa import environment_record, sha256, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Train C0B only on a fixed split of the DQA training CSV; never reads test.')
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--liqe-ckpt', required=True)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-dir', default=(
        'outputs/phase5_calibrated/c0b_deterministic/formal_seed20/SHRQ-Regular'))
    parser.add_argument('--manifest-output', default=(
        'artifacts/phase5_calibrated/c0b_deterministic/manifest.json'))
    parser.add_argument('--frozen-split-audit', default='artifacts/shrq_regular_split_audit.json')
    parser.add_argument('--prepare-manifest-only', action='store_true')
    parser.add_argument('--test-after-selection', default='false')
    args = parser.parse_args(argv)
    if args.test_after_selection != 'false':
        parser.error('C0B is train-only; test-after-selection must be false')
    return args


def set_determinism(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def resolve_device(requested):
    if requested.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(requested)


def _write_manifest(args):
    manifest = build_calibration_manifest(args.train_csv, seed=args.seed)
    evidence_path = Path(args.frozen_split_audit).resolve()
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    intersections = evidence.get('intersections', {})
    if intersections.get('train_val', {}).get('content_id') != []:
        raise RuntimeError('Frozen split audit does not prove train/val content separation')
    if intersections.get('train_test', {}).get('content_id') != []:
        raise RuntimeError('Frozen split audit does not prove train/test content separation')
    manifest['frozen_split_overlap_evidence'] = {
        'path': str(evidence_path),
        'sha256': sha256(evidence_path),
        'source': 'pre-freeze audit; no DQA val/test CSV opened by C0B',
        'train_val_content_intersection': intersections['train_val']['content_id'],
        'train_test_content_intersection': intersections['train_test']['content_id'],
    }
    manifest_path = Path(args.manifest_output)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding='utf-8'))
        if existing != manifest:
            raise FileExistsError(
                f'Refusing to replace a different fixed manifest: {manifest_path}')
    else:
        write_json(manifest_path, manifest)
    return manifest, manifest_path


def _evaluate(backbone, calibrator, loader, device):
    backbone.eval(); calibrator.eval()
    raw_all, calibrated_all, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            features, raw, _, _ = backbone.local_artifact_outputs(
                batch['local_views'].to(device))
            raw_all.append(raw.cpu())
            calibrated_all.append(calibrator(features).cpu())
            labels.append(batch['artifact_label'].cpu())
    return _metrics(torch.cat(raw_all), torch.cat(calibrated_all), torch.cat(labels))


def train(args):
    set_determinism(args.seed)
    manifest, manifest_path = _write_manifest(args)
    if args.prepare_manifest_only:
        return {'manifest': str(manifest_path.resolve()), 'test_accessed': False}
    device = resolve_device(args.device)
    output = Path(args.output_dir)
    if (output / 'best.pt').exists() or (output / 'last.pt').exists():
        raise FileExistsError(f'Refusing to overwrite C0B run: {output}')
    output.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    frame = pd.read_csv(args.train_csv)
    mos_column = next(column for column in frame.columns if column.lower() == 'mos')
    norm = {'mos_min': float(frame[mos_column].min()),
            'mos_max': float(frame[mos_column].max())}
    train_loader = set_calibration_dataset(
        args.train_csv, args.image_root, **norm,
        content_ids=manifest['train']['content_ids'], grid_size=2,
        train=True, deterministic=False, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    holdout_loader = set_calibration_dataset(
        args.train_csv, args.image_root, **norm,
        content_ids=manifest['holdout']['content_ids'], grid_size=2,
        train=False, deterministic=True,
        instances_per_sample=manifest['fixed_holdout']['instances_per_clean_image'],
        fixed_holdout_records=manifest['fixed_holdout']['records'],
        batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, pin_memory=device.type == 'cuda')
    backbone = CalibratedLIQE(device, args.liqe_ckpt).to(device)
    backbone.freeze_for_c0()
    if device.type == 'cuda':
        backbone.float()
    calibrator = PromptInitializedCosineCalibrator(
        backbone.artifact_text_features).to(device)
    optimizer = torch.optim.AdamW([
        {'params': [calibrator.prototypes, calibrator.bias], 'lr': 1e-3},
        {'params': [calibrator.log_temperature], 'lr': 1e-4},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    config = {
        **vars(args), 'test_accessed': False,
        'manifest': str(manifest_path.resolve()),
        'determinism': {
            'python_random_seeded': True, 'numpy_seeded': True,
            'torch_seeded': True, 'torch_cuda_seeded': torch.cuda.is_available(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        },
    }
    write_json(output / 'config.json', config)
    write_json(output / 'environment.json', environment_record(device))
    history, best_score = [], -1.0
    for epoch in range(args.epochs):
        backbone.eval(); calibrator.train()
        losses, label_counts = [], torch.zeros(7, dtype=torch.long)
        for batch in train_loader:
            with torch.no_grad():
                features, _, _, _ = backbone.local_artifact_outputs(
                    batch['local_views'].to(device))
            labels = batch['artifact_label'].to(device).flatten()
            logits = calibrator(features).flatten(0, 1)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            label_counts += torch.bincount(labels.cpu(), minlength=7)
        scheduler.step()
        record = {
            'epoch': epoch, 'train_ce': float(np.mean(losses)),
            'train_local_classification_instances': int(label_counts.sum()),
            'train_label_counts': label_counts.tolist(),
            **_evaluate(backbone, calibrator, holdout_loader, device),
        }
        history.append(record)
        if record['calibrated']['macro_accuracy'] > best_score:
            best_score = record['calibrated']['macro_accuracy']
            torch.save({
                'epoch': epoch, 'model_state_dict': calibrator.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(), 'config': config,
            }, output / 'best.pt')
        torch.save({
            'epoch': epoch, 'model_state_dict': calibrator.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(), 'config': config,
        }, output / 'last.pt')
    write_json(output / 'history.json', history)
    return {
        'best_epoch': max(history, key=lambda value: value['calibrated']['macro_accuracy'])['epoch'],
        'best_macro_accuracy': best_score,
        'checkpoint': str((output / 'best.pt').resolve()),
        'checkpoint_sha256': sha256(output / 'best.pt'),
        'manifest': str(manifest_path.resolve()),
        'test_accessed': False,
    }


def main(argv=None):
    result = train(parse_args(argv))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
