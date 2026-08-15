import argparse
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from CalibratedLIQE import CalibratedLIQE
from Calibrated_Loss import CalibratedDQALoss
from ImageDataset_DQA import (
    calibration_content_split, set_calibration_dataset, set_dqa_dataset,
)
from train_hetero_dqa import configure_amp, environment_record, sha256, write_json


def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('c0', 'c1', 'c2'), required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--val-csv')
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--grid-size', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--liqe-ckpt', required=True)
    parser.add_argument('--c0-ckpt')
    parser.add_argument('--c0-report')
    parser.add_argument('--lr-backbone', type=float, default=1e-6)
    parser.add_argument('--lr-head', type=float, default=1e-4)
    parser.add_argument('--ce-weight', type=float, default=0.02)
    parser.add_argument('--stats-weight', type=float, default=1e-3)
    parser.add_argument('--output-root', default='outputs/phase5_calibrated')
    parser.add_argument('--run-name', default='formal_seed20')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--test-after-selection', default='false')
    args = parser.parse_args()
    if str(args.test_after_selection).lower() != 'false':
        parser.error('LAC-SRC is train/val-only; test-after-selection must be false')
    if args.stage in ('c1', 'c2') and (not args.val_csv or not args.c0_ckpt
                                        or not args.c0_report):
        parser.error('C1/C2 require --val-csv --c0-ckpt --c0-report')
    if args.epochs is None:
        args.epochs = 5 if args.stage == 'c0' else 12
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(value):
    if value.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(value)


def optimizer(model, args):
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith('model.') else head).append(parameter)
    groups = []
    if backbone:
        groups.append({'params': backbone, 'lr': args.lr_backbone})
    if head:
        groups.append({'params': head, 'lr': args.lr_head})
    return AdamW(groups, weight_decay=1e-3)


def normalization(train_csv):
    frame = pd.read_csv(train_csv)
    mos = next(column for column in frame.columns if column.lower() == 'mos')
    return {
        'mos_min': float(frame[mos].min()),
        'mos_max': float(frame[mos].max()),
        'source': str(Path(train_csv).resolve()),
    }


def calibration_metrics(model, loader, device):
    model.eval()
    raw_labels, calibrated_labels, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            _, raw, calibrated, _ = model.local_artifact_outputs(
                batch['local_views'].to(device))
            labels.extend(batch['artifact_label'].flatten().tolist())
            raw_labels.extend(raw.argmax(-1).flatten().cpu().tolist())
            calibrated_labels.extend(calibrated.argmax(-1).flatten().cpu().tolist())
    labels = np.asarray(labels)
    result = {'confusion_matrix': []}
    for name, prediction in (('raw', raw_labels), ('calibrated', calibrated_labels)):
        prediction = np.asarray(prediction)
        per_class = []
        confusion = np.zeros((7, 7), dtype=int)
        for truth, guess in zip(labels, prediction):
            confusion[truth, guess] += 1
        for index in range(7):
            count = (labels == index).sum()
            per_class.append(float((prediction[labels == index] == index).mean())
                             if count else None)
        result[f'{name}_macro_accuracy'] = float(
            np.mean([value for value in per_class if value is not None]))
        result[f'{name}_per_class_accuracy'] = per_class
        result[f'{name}_confusion_matrix'] = confusion.tolist()
    result['macro_accuracy_gain'] = (
        result['calibrated_macro_accuracy'] - result['raw_macro_accuracy'])
    return result


def save_checkpoint(path, model, opt, scheduler, epoch, best, args):
    torch.save({
        'epoch': epoch, 'best_val_raw_srocc': best,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': opt.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': vars(args),
    }, path)


def run_c0(args, device, output, norm):
    train_ids, holdout_ids = calibration_content_split(args.train_csv, args.seed)
    train_loader = set_calibration_dataset(
        args.train_csv, args.image_root, norm['mos_min'], norm['mos_max'],
        train_ids, grid_size=args.grid_size, train=True, deterministic=False,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    holdout_loader = set_calibration_dataset(
        args.train_csv, args.image_root, norm['mos_min'], norm['mos_max'],
        holdout_ids, grid_size=args.grid_size, train=False, deterministic=True,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    model = CalibratedLIQE(device, args.liqe_ckpt).to(device)
    model.freeze_for_c0()
    if device.type == 'cuda':
        model.float()
    opt = optimizer(model, args)
    scheduler = CosineAnnealingLR(opt, T_max=args.epochs)
    scaler, precision = configure_amp(model, device, args.amp)
    history, best = [], -float('inf')
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type,
                                    enabled=precision['autocast_enabled']):
                _, _, calibrated, _ = model.local_artifact_outputs(
                    batch['local_views'].to(device))
                loss = torch.nn.functional.cross_entropy(
                    calibrated.flatten(0, 1),
                    batch['artifact_label'].to(device).flatten())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        metrics = calibration_metrics(model, holdout_loader, device)
        history.append({'epoch': epoch, 'ce': float(np.mean(losses)), **metrics})
        if metrics['calibrated_macro_accuracy'] > best:
            best = metrics['calibrated_macro_accuracy']
            save_checkpoint(output / 'best.pt', model, opt, scheduler, epoch,
                            best, args)
        save_checkpoint(output / 'last.pt', model, opt, scheduler, epoch, best,
                        args)
    report = {
        'test_accessed': False, 'stage': 'c0', 'content_split': {
            'train_content_ids': sorted(train_ids),
            'holdout_content_ids': sorted(holdout_ids),
            'disjoint': not bool(train_ids & holdout_ids),
        }, 'history': history, 'best_holdout': max(
            history, key=lambda item: item['calibrated_macro_accuracy']),
        'continuation_allowed': (
            max(item['macro_accuracy_gain'] for item in history) >= 0.05),
        'normalization': norm, 'git_commit': __import__('subprocess').run(
            ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True,
            text=True).stdout.strip(), 'environment': environment_record(device),
        'checkpoint_sha256': sha256(output / 'best.pt'),
    }
    artifact = Path('artifacts/phase5_calibrated/c0_calibration_report.json')
    artifact.parent.mkdir(parents=True, exist_ok=True)
    write_json(artifact, report)
    return report


def run_dqa(args, device, output, norm):
    c0 = json.loads(Path(args.c0_report).read_text())
    if not c0['continuation_allowed']:
        raise RuntimeError('C0 macro accuracy gain is below the required +5pp')
    use_stats = args.stage == 'c2'
    model = CalibratedLIQE(device, args.c0_ckpt,
                           use_spatial_stats=use_stats).to(device)
    model.freeze_for_dqa(use_stats)
    if device.type == 'cuda':
        model.float()
    opt = optimizer(model, args)
    scheduler = CosineAnnealingLR(opt, T_max=args.epochs)
    scaler, precision = configure_amp(model, device, args.amp)
    criterion = CalibratedDQALoss(args.ce_weight, args.stats_weight)
    train_loader = set_dqa_dataset(
        args.train_csv, args.image_root, norm['mos_min'], norm['mos_max'],
        grid_size=args.grid_size, train=True, heterogeneous=True,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    val_loader = set_dqa_dataset(
        args.val_csv, args.image_root, norm['mos_min'], norm['mos_max'],
        grid_size=args.grid_size, train=False, heterogeneous=False,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    history, best = [], -float('inf')
    for epoch in range(args.epochs):
        model.train()
        rows = []
        for batch in train_loader:
            clean = batch['I'].to(device)
            coords = batch['coords'].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type,
                                    enabled=precision['autocast_enabled']):
                clean_output = model(clean, coords)
                hetero = model.local_artifact_outputs(
                    batch['I_hetero'][:, 1:].to(device))
                hetero_output = {
                    'calibrated_artifact_logits': hetero[2]}
                loss, values = criterion(
                    clean_output, batch['mos'].to(device), hetero_output,
                    batch['artifact_label'].to(device), use_stats)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            rows.append({key: float(value) for key, value in values.items()})
        scheduler.step()
        model.eval()
        prediction_rows, stats = [], []
        with torch.no_grad():
            for batch in val_loader:
                output_batch = model(batch['I'].to(device), batch['coords'].to(device))
                prediction = output_batch['quality'].cpu().numpy()
                raw = prediction * (norm['mos_max'] - norm['mos_min']) + norm['mos_min']
                stats.append(torch.stack([
                    output_batch['mu'], output_batch['sigma'],
                    output_batch['edge'], output_batch['delta_quality']], dim=1).cpu())
                for index, value in enumerate(raw):
                    prediction_rows.append({
                        'image_path': batch['image_path'][index],
                        'raw_mos': float(batch['raw_mos'][index]),
                        'prediction': float(value),
                        'content_id': batch['content_id'][index],
                        'algorithm_id': batch['algorithm_id'][index],
                        'dataset': batch['dataset'][index],
                        'split': 'val',
                    })
        frame = pd.DataFrame(prediction_rows)
        val_srocc = float(spearmanr(frame['raw_mos'], frame['prediction']).statistic)
        record = {'epoch': epoch, 'train': {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]},
            'val_raw_srocc': val_srocc}
        history.append(record)
        if np.isfinite(val_srocc) and val_srocc > best:
            best = val_srocc
            save_checkpoint(output / 'best.pt', model, opt, scheduler, epoch,
                            best, args)
            frame.to_csv(output / 'val_predictions_best.csv', index=False)
            stats_tensor = torch.cat(stats)
            best_stats = {
                key: {'mean': float(stats_tensor[:, index].mean()),
                      'var': float(stats_tensor[:, index].var(unbiased=False))}
                for index, key in enumerate(('mu', 'sigma', 'edge', 'delta_quality'))}
        save_checkpoint(output / 'last.pt', model, opt, scheduler, epoch, best,
                        args)
    write_json(output / 'history.json', history)
    best_payload = torch.load(output / 'best.pt', map_location='cpu',
                              weights_only=False)
    report = {
        'test_accessed': False, 'stage': args.stage, 'train_csv': args.train_csv,
        'val_csv': args.val_csv, 'normalization': norm, 'history': history,
        'best_epoch': best_payload['epoch'], 'best_val_raw_srocc': best,
        'best_checkpoint': str(output / 'best.pt'),
        'best_checkpoint_sha256': sha256(output / 'best.pt'),
        'loss_weights': {'ce': args.ce_weight, 'stats': args.stats_weight},
        'environment': environment_record(device),
        'git_commit': __import__('subprocess').run(
            ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True,
            text=True).stdout.strip(),
    }
    if use_stats:
        alpha = best_payload['model_state_dict']
        report['alpha'] = {
            key: float(alpha[key]) for key in
            ('alpha_mu', 'alpha_sigma', 'alpha_edge')}
        report['val_statistics'] = best_stats
    artifact = Path(f'artifacts/phase5_calibrated/{args.stage}_result.json')
    artifact.parent.mkdir(parents=True, exist_ok=True)
    write_json(artifact, report)


def main():
    args = args_parser()
    set_seed(args.seed)
    device = resolve_device(args.device)
    norm = normalization(args.train_csv)
    output = Path(args.output_root) / args.stage / args.run_name / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'config.json', vars(args))
    write_json(output / 'normalization.json', norm)
    if args.stage == 'c0':
        run_c0(args, device, output, norm)
    else:
        run_dqa(args, device, output, norm)


if __name__ == '__main__':
    main()
