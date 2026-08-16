"""Strictly paired P0/C3 A1 experiments using train/validation only."""

import argparse
import json
import os
import random
import shlex
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from HeteroLIQE import MeanPromptDQA
from ImageDataset_DQA import ImageDatasetDQA, _seed_worker, set_dqa_dataset
from content_grouped_sampler import ContentGroupedBatchSampler, manifest_sha256
from pairrank_loss import ContentPairRankingLoss
from train_hetero_dqa import configure_amp, environment_record, sha256, write_json


STAGES = ('p0_grouped_huber', 'c3_pairrank_a1')
A1_FROZEN_SROCC = 0.8695014662756597


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='P0/C3 grouped A1 training; train/validation only.')
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--val-csv', required=True)
    # Accepted only to prove isolation. This path is never validated or opened.
    parser.add_argument('--test-csv')
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--grid-size', type=int, choices=(2,), default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--liqe-ckpt', required=True)
    parser.add_argument('--lr-backbone', type=float, default=1e-6)
    parser.add_argument('--weight-decay', type=float, default=1e-3)
    parser.add_argument('--rank-weight', type=float, default=None)
    parser.add_argument('--rank-temperature', type=float, default=0.10)
    parser.add_argument('--rank-min-gap', type=float, default=0.05)
    parser.add_argument('--output-root', default='outputs/phase6_pairrank')
    parser.add_argument('--artifact-root', default='artifacts/phase6_pairrank')
    parser.add_argument('--run-name', default='formal_seed20')
    parser.add_argument('--expected-sampler-manifest')
    parser.add_argument('--resume')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--test-after-selection', default='false')
    args = parser.parse_args(argv)
    if str(args.test_after_selection).lower() != 'false':
        parser.error('P0/C3 are train/val-only; test-after-selection must be false')
    expected_weight = 0.0 if args.stage == 'p0_grouped_huber' else 0.01
    if args.rank_weight is None:
        args.rank_weight = expected_weight
    if args.rank_weight != expected_weight:
        parser.error(f'{args.stage} requires rank-weight={expected_weight}')
    if args.seed != 20 or args.grid_size != 2 or args.batch_size != 8:
        parser.error('Phase 6 requires seed=20, grid-size=2, batch-size=8')
    return args


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def resolve_device(requested):
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA requested but unavailable; falling back to CPU')
        return torch.device('cpu')
    return torch.device(requested)


def git_commit():
    result = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def optimizer_for(model, args):
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError('No trainable A1 visual parameters')
    return AdamW([
        {'name': 'visual_last_three_blocks_ln_proj',
         'params': parameters, 'lr': args.lr_backbone},
    ], weight_decay=args.weight_decay)


def make_train_loader(dataset, sampler, epoch, num_workers, pin_memory):
    sampler.set_epoch(epoch)
    generator = torch.Generator().manual_seed(sampler.seed + int(epoch))
    return DataLoader(
        dataset, batch_sampler=sampler, num_workers=num_workers,
        pin_memory=pin_memory, worker_init_fn=_seed_worker,
        generator=generator, persistent_workers=False)


def checkpoint_payload(model, optimizer, scheduler, epoch, best_srocc, args):
    return {
        'epoch': int(epoch),
        'sampler_epoch': int(epoch) + 1,
        'best_val_raw_srocc': float(best_srocc),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': vars(args),
    }


def restore_training_state(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = int(checkpoint['epoch']) + 1
    sampler_epoch = int(checkpoint['sampler_epoch'])
    if sampler_epoch != start_epoch:
        raise ValueError('checkpoint sampler epoch does not match training epoch')
    return {
        'start_epoch': start_epoch,
        'sampler_epoch': sampler_epoch,
        'best_val_raw_srocc': float(checkpoint['best_val_raw_srocc']),
    }


def train_epoch(model, loader, optimizer, scaler, device, criterion, rank_weight):
    model.train()
    totals = {
        'huber_sum': 0.0, 'rank_sum': 0.0, 'total_sum': 0.0,
        'batch_count': 0, 'valid_pair_count': 0,
        'correct_pair_count': 0, 'image_presentations': 0, 'gaps': [],
    }
    amp_enabled = scaler.is_enabled()
    for batch in loader:
        images = batch['I'].to(device)
        coords = batch['coords'].to(device)
        target = batch['mos'].to(device)
        content_ids = list(batch['content_id'])
        if len(set(content_ids)) != 1:
            raise RuntimeError('Grouped batch contains multiple content IDs')
        if len(set(batch['image_path'])) != len(content_ids):
            raise RuntimeError('Grouped batch contains duplicate image paths')
        if len(set(batch['algorithm_id'])) != len(content_ids):
            raise RuntimeError('Grouped batch contains duplicate algorithms')
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
                device_type=device.type, enabled=amp_enabled):
            # Metadata deliberately does not cross the model boundary.
            prediction = model(images, coords)['quality']
            huber = F.smooth_l1_loss(prediction, target)
            rank, diagnostics = criterion(prediction, target, content_ids)
            total = huber + rank_weight * rank
        if not torch.isfinite(total):
            raise FloatingPointError('Non-finite P0/C3 training loss')
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()
        totals['huber_sum'] += float(huber.detach())
        totals['rank_sum'] += float(rank.detach())
        totals['total_sum'] += float(total.detach())
        totals['batch_count'] += 1
        totals['image_presentations'] += len(content_ids)
        totals['valid_pair_count'] += diagnostics['valid_pair_count']
        totals['correct_pair_count'] += diagnostics['correct_pair_count']
        totals['gaps'].extend(diagnostics['gaps'].float().cpu().tolist())
    count = totals['batch_count']
    gaps = np.asarray(totals['gaps'], dtype=float)
    pair_count = totals['valid_pair_count']
    return {
        'huber': totals['huber_sum'] / count,
        'rank': totals['rank_sum'] / count,
        'total': totals['total_sum'] / count,
        'rank_weight': float(rank_weight),
        'valid_pair_count': int(pair_count),
        'rank_accuracy': (
            totals['correct_pair_count'] / pair_count if pair_count else 0.0),
        'mos_gap_mean': float(gaps.mean()) if len(gaps) else None,
        'mos_gap_percentiles': (
            {str(q): float(np.percentile(gaps, q)) for q in (0, 25, 50, 75, 100)}
            if len(gaps) else {}),
        'steps': int(count),
        'image_presentations': int(totals['image_presentations']),
    }


def raw_prediction(normalized, normalization):
    return normalized * (
        normalization['mos_max'] - normalization['mos_min']
    ) + normalization['mos_min']


def validate(model, loader, device, normalization, checkpoint_path):
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch['I'].to(device), batch['coords'].to(device))
            values = raw_prediction(
                output['quality'].float().cpu().numpy(), normalization)
            for index, value in enumerate(values):
                rows.append({
                    'image_path': batch['image_path'][index],
                    'raw_mos': float(batch['raw_mos'][index]),
                    'prediction': float(value),
                    'content_id': batch['content_id'][index],
                    'algorithm_id': batch['algorithm_id'][index],
                    'dataset': batch['dataset'][index],
                    'split': 'val',
                    'checkpoint': str(checkpoint_path),
                })
    frame = pd.DataFrame(rows)
    srocc = float(spearmanr(frame['raw_mos'], frame['prediction']).statistic)
    return frame, srocc


def _write_and_check_manifest(args, sampler, frame, output, artifact_root):
    manifest = sampler.build_manifest(frame, args.epochs)
    digest = manifest_sha256(manifest)
    payload = {'manifest': manifest, 'manifest_sha256': digest}
    output_manifest = output / 'sampler_manifest.json'
    artifact_manifest = artifact_root / f'{args.stage}_sampler_manifest.json'
    write_json(output_manifest, payload)
    write_json(artifact_manifest, payload)
    if args.expected_sampler_manifest:
        expected_path = Path(args.expected_sampler_manifest)
        expected = json.loads(expected_path.read_text(encoding='utf-8'))
        expected_digest = expected.get('manifest_sha256')
        recomputed = manifest_sha256(expected['manifest'])
        if expected_digest != recomputed or digest != expected_digest:
            raise ValueError(
                f'sampler manifest mismatch: current={digest}, '
                f'expected={expected_digest}, recomputed={recomputed}')
    return digest, output_manifest, artifact_manifest


def run_training(args, device):
    output = (Path(args.output_root) / args.stage / args.run_name
              / f'seed_{args.seed}' / args.dataset)
    artifact_root = Path(args.artifact_root)
    output.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)

    train_frame = pd.read_csv(args.train_csv)
    mos_column = next(
        column for column in train_frame.columns if column.lower() == 'mos')
    normalization = {
        'mos_min': float(train_frame[mos_column].min()),
        'mos_max': float(train_frame[mos_column].max()),
        'source': str(Path(args.train_csv).resolve()),
    }
    train_dataset = ImageDatasetDQA(
        args.train_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=2, train=True,
        heterogeneous=False)
    sampler = ContentGroupedBatchSampler(
        train_dataset.data, seed=args.seed, expected_group_size=args.batch_size)
    sampler_hash, output_manifest, artifact_manifest = _write_and_check_manifest(
        args, sampler, train_dataset.data, output, artifact_root)

    val_loader = set_dqa_dataset(
        args.val_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=2, train=False,
        heterogeneous=False, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    train_contents = set(train_dataset.data['content_id'].astype(str))
    val_contents = set(val_loader.dataset.data['content_id'].astype(str))
    if train_contents & val_contents:
        raise ValueError('train/validation content overlap')
    print(
        f'samples train={len(train_dataset)} val={len(val_loader.dataset)}; '
        f'steps={len(sampler)}; test not accessed')

    model = MeanPromptDQA(device, 'dehaze', args.liqe_ckpt)
    model.freeze_backbone(last_n_blocks=3)
    model = model.to(device)
    if device.type == 'cuda':
        model.float()
    optimizer = optimizer_for(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler, precision = configure_amp(model, device, args.amp)
    criterion = ContentPairRankingLoss(
        temperature=args.rank_temperature, min_gap=args.rank_min_gap)
    environment = environment_record(device)
    command = shlex.join([sys.executable, *sys.argv])
    commit = git_commit()
    config = vars(args).copy()
    config.update({
        'model': 'MeanPromptDQA',
        'prompt_type': 'dehaze',
        'view_aggregation': 'arithmetic_mean_joint_logits',
        'visual_unfreeze': 'last_3_blocks_ln_post_proj',
        'text_encoder_frozen': True,
        'logit_scale_frozen': True,
        'strict_deterministic': True,
        'worker_seed': 'torch.initial_seed modulo 2**32',
        'data_generator_seed': 'seed + epoch',
        'test_accessed': False,
    })
    write_json(output / 'config.json', config)
    write_json(output / 'normalization.json', normalization)
    write_json(output / 'environment.json', environment)
    write_json(output / 'protocol.json', {
        'train_csv': str(Path(args.train_csv).resolve()),
        'train_csv_sha256': sha256(args.train_csv),
        'val_csv': str(Path(args.val_csv).resolve()),
        'val_csv_sha256': sha256(args.val_csv),
        'liqe_checkpoint': str(Path(args.liqe_ckpt).resolve()),
        'liqe_checkpoint_sha256': sha256(args.liqe_ckpt),
        'sampler_manifest': str(output_manifest.resolve()),
        'sampler_manifest_artifact': str(artifact_manifest.resolve()),
        'sampler_manifest_sha256': sampler_hash,
        'model_forward_signature': 'forward(x, coords=None)',
        'model_forward_arguments_used': ['I', 'coords'],
        'test_accessed': False,
        'val_only_selection': True,
    })

    start_epoch, best_srocc, history = 0, -float('inf'), []
    if args.resume:
        restored = restore_training_state(
            args.resume, model, optimizer, scheduler, device)
        start_epoch = restored['start_epoch']
        best_srocc = restored['best_val_raw_srocc']
        history_path = output / 'history.json'
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding='utf-8'))

    best_path = output / 'best.pt'
    last_path = output / 'last.pt'
    for epoch in range(start_epoch, args.epochs):
        train_loader = make_train_loader(
            train_dataset, sampler, epoch, args.num_workers,
            pin_memory=device.type == 'cuda')
        losses = train_epoch(
            model, train_loader, optimizer, scaler, device, criterion,
            args.rank_weight)
        scheduler.step()
        val_frame, val_srocc = validate(
            model, val_loader, device, normalization, last_path)
        record = {
            'epoch': epoch,
            'train': losses,
            'val_raw_srocc': val_srocc if np.isfinite(val_srocc) else None,
            'learning_rates': [group['lr'] for group in optimizer.param_groups],
            'sampler_epoch': epoch,
        }
        history.append(record)
        write_json(output / 'history.json', history)
        print(json.dumps(record, allow_nan=False))
        if np.isfinite(val_srocc) and val_srocc > best_srocc:
            best_srocc = val_srocc
            torch.save(checkpoint_payload(
                model, optimizer, scheduler, epoch, best_srocc, args), best_path)
            val_frame['checkpoint'] = str(best_path)
            val_frame.to_csv(output / 'val_predictions_best.csv', index=False)

    if history:
        torch.save(checkpoint_payload(
            model, optimizer, scheduler, history[-1]['epoch'], best_srocc, args),
            last_path)
    best_epoch = next(
        row['epoch'] for row in history
        if row['val_raw_srocc'] == max(
            item['val_raw_srocc'] for item in history
            if item['val_raw_srocc'] is not None))
    result = {
        'stage': args.stage,
        'git_commit': commit,
        'command': command,
        'history': history,
        'best_epoch': int(best_epoch),
        'best_val_raw_srocc': float(best_srocc),
        'best_checkpoint': str(best_path.resolve()),
        'best_checkpoint_sha256': sha256(best_path),
        'sampler_manifest': str(output_manifest.resolve()),
        'sampler_manifest_sha256': sampler_hash,
        'normalization': normalization,
        'environment': environment,
        'precision': precision,
        'frozen_a1_grid2_val_raw_srocc': A1_FROZEN_SROCC,
        'test_accessed': False,
        'test_csv_opened': False,
        'selection_split': 'val',
    }
    result_path = artifact_root / (
        'p0_result.json' if args.stage == 'p0_grouped_huber'
        else 'c3_result.json')
    write_json(result_path, result)
    print(json.dumps({
        'training_complete': True,
        'stage': args.stage,
        'best_val_raw_srocc': best_srocc,
        'best_epoch': best_epoch,
        'sampler_manifest_sha256': sampler_hash,
        'test_accessed': False,
        'result': str(result_path),
    }, indent=2))
    return result


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    run_training(args, resolve_device(args.device))


if __name__ == '__main__':
    main()
