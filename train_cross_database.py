"""Frozen B1/A1 paired cross-database train/validation experiments."""

import argparse
import hashlib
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

from HeteroLIQE import GLHRAB1, MeanPromptDQA
from ImageDataset_DQA import ImageDatasetDQA, _seed_worker, set_dqa_dataset
from dqa_metrics import compute_dqa_metrics
from epoch_order_sampler import EpochShuffleBatchSampler, manifest_sha256
from train_hetero_dqa import configure_amp, environment_record, sha256, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Frozen Phase 7 B1/A1 train/validation-only runner.')
    parser.add_argument('--stage', choices=('b1', 'a1', 'h0', 'h1'), required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--val-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--manifest-reference', required=True)
    parser.add_argument('--liqe-ckpt', required=True)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--grid-size', type=int, choices=(2,), default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--lr-backbone', type=float, default=1e-6)
    parser.add_argument('--weight-decay', type=float, default=1e-3)
    parser.add_argument('--output-root', default='outputs/phase7_cross_database')
    parser.add_argument('--artifact-root', default='artifacts/phase7_cross_database')
    parser.add_argument('--run-name', default='formal_seed20')
    parser.add_argument('--resume')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--test-after-selection', default='false')
    args = parser.parse_args(argv)
    if str(args.test_after_selection).lower() != 'false':
        parser.error('Phase 7 is train/validation-only')
    if args.seed != 20 or args.grid_size != 2 or args.batch_size != 8:
        parser.error('Phase 7 requires seed=20, grid-size=2, batch-size=8')
    if args.epochs != 12:
        parser.error('Phase 7 requires all 12 preregistered epochs')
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


def resolve_device(value):
    if value.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA requested but unavailable; falling back to CPU')
        return torch.device('cpu')
    return torch.device(value)


def git_commit():
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True,
        text=True).stdout.strip()


def train_normalization(frame, train_csv):
    mos = pd.to_numeric(frame['mos'], errors='raise')
    return {
        'mos_min': float(mos.min()), 'mos_max': float(mos.max()),
        'source': str(Path(train_csv).resolve()),
        'source_sha256': sha256(train_csv),
    }


def best_history_record(history):
    return max(history, key=lambda row: row['val_raw_srocc'])


def trainable_state_sha256(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        value = parameter.detach().float().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def verify_official_checkpoint(model, checkpoint_path):
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(state, dict):
        raise ValueError('Official LIQE checkpoint must be a state dictionary')
    model_state = model.model.state_dict()
    matching = [key for key, value in state.items()
                if key in model_state and model_state[key].shape == value.shape]
    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))
    if len(matching) != 302 or missing or unexpected:
        raise RuntimeError(
            f'Official checkpoint mismatch: matching={len(matching)}/302, '
            f'missing={missing}, unexpected={unexpected}')
    return {
        'matching_keys': len(matching), 'expected_keys': 302,
        'missing_keys': [], 'unexpected_keys': [], 'strict_match': True,
        'path': str(Path(checkpoint_path).resolve()),
        'sha256': sha256(checkpoint_path),
    }


def optimizer_for(model, args):
    trainable = [parameter for parameter in model.parameters()
                 if parameter.requires_grad]
    if not trainable:
        raise RuntimeError('No trainable visual parameters')
    return AdamW([{
        'name': 'visual_last_three_blocks_ln_post_proj',
        'params': trainable, 'lr': args.lr_backbone,
    }], weight_decay=args.weight_decay)


def make_train_loader(dataset, sampler, epoch, workers, pin_memory):
    sampler.set_epoch(epoch)
    generator = torch.Generator().manual_seed(sampler.seed + int(epoch))
    return DataLoader(
        dataset, batch_sampler=sampler, num_workers=workers,
        pin_memory=pin_memory, worker_init_fn=_seed_worker,
        generator=generator, persistent_workers=False)


def capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if torch.cuda.is_available() and state.get('torch_cuda'):
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def checkpoint_payload(model, optimizer, scheduler, epoch, best, args):
    return {
        'epoch': int(epoch), 'data_order_epoch': int(epoch) + 1,
        'best_val_raw_srocc': float(best),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'rng_state': capture_rng_state(),
        'config': vars(args),
    }


def restore_training_state(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = int(checkpoint['epoch']) + 1
    data_order_epoch = int(checkpoint['data_order_epoch'])
    if start_epoch != data_order_epoch:
        raise ValueError('Resume data-order epoch mismatch')
    restore_rng_state(checkpoint['rng_state'])
    return {
        'start_epoch': start_epoch,
        'data_order_epoch': data_order_epoch,
        'best_val_raw_srocc': float(checkpoint['best_val_raw_srocc']),
    }


def raw_prediction(value, normalization):
    return value * (normalization['mos_max'] - normalization['mos_min']) \
        + normalization['mos_min']


def train_epoch(model, loader, optimizer, scaler, device):
    model.train()
    loss_sum, steps, presentations = 0.0, 0, 0
    for batch in loader:
        images = batch['I'].to(device)
        coords = batch['coords'].to(device)
        target = batch['mos'].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
                device_type=device.type, enabled=scaler.is_enabled()):
            # Audit metadata never crosses this model boundary.
            prediction = model(images, coords)['quality']
            loss = F.smooth_l1_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite Phase 7 Huber loss')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.detach())
        steps += 1
        presentations += len(target)
    return {
        'huber': loss_sum / steps,
        'total': loss_sum / steps,
        'steps': steps,
        'image_presentations': presentations,
    }


def validate(model, loader, device, normalization, checkpoint_path):
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch['I'].to(device), batch['coords'].to(device))
            predictions = raw_prediction(
                output['quality'].float().cpu().numpy(), normalization)
            for index, prediction in enumerate(predictions):
                rows.append({
                    'image_path': batch['image_path'][index],
                    'raw_mos': float(batch['raw_mos'][index]),
                    'prediction': float(prediction),
                    'content_id': batch['content_id'][index],
                    'algorithm_id': batch['algorithm_id'][index],
                    'dataset': batch['dataset'][index],
                    'split': 'val',
                    'checkpoint': str(checkpoint_path),
                })
    frame = pd.DataFrame(rows)
    metrics = compute_dqa_metrics(frame['raw_mos'], frame['prediction'])
    return frame, metrics


def load_manifest_reference(path, expected):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    digest = manifest_sha256(payload['manifest'])
    if digest != payload.get('manifest_sha256') or digest != manifest_sha256(expected):
        raise ValueError('Canonical data-order manifest mismatch')
    return digest


def run_training(args, device):
    output = (Path(args.output_root) / args.dataset / args.stage
              / args.run_name / f'seed_{args.seed}')
    artifact = Path(args.artifact_root) / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    artifact.mkdir(parents=True, exist_ok=True)

    train_frame = pd.read_csv(args.train_csv)
    normalization = train_normalization(train_frame, args.train_csv)
    train_dataset = ImageDatasetDQA(
        args.train_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=2, train=True,
        heterogeneous=False)
    sampler = EpochShuffleBatchSampler(
        len(train_dataset), batch_size=8, seed=args.seed)
    manifest = sampler.build_manifest(train_dataset.data, args.epochs)
    manifest_hash = load_manifest_reference(args.manifest_reference, manifest)
    val_loader = set_dqa_dataset(
        args.val_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=2, train=False,
        heterogeneous=False, batch_size=8, num_workers=args.num_workers,
        seed=args.seed, pin_memory=device.type == 'cuda')
    if set(train_dataset.data['image_path'].astype(str)) & set(
            val_loader.dataset.data['image_path'].astype(str)):
        raise ValueError('Train/validation image overlap')
    if set(train_dataset.data['content_id'].astype(str)) & set(
            val_loader.dataset.data['content_id'].astype(str)):
        raise ValueError('Train/validation content overlap')

    prompt_type = 'general' if args.stage in ('b1', 'h0', 'h1') else 'dehaze'
    model = (GLHRAB1(device, args.liqe_ckpt) if args.stage == 'h1'
             else MeanPromptDQA(device, prompt_type, args.liqe_ckpt))
    model.freeze_backbone(last_n_blocks=3)
    model = model.to(device)
    if device.type == 'cuda':
        model.float()
    official_audit = verify_official_checkpoint(model, args.liqe_ckpt)
    initial_trainable_hash = trainable_state_sha256(model)
    optimizer = optimizer_for(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=12)
    scaler, precision = configure_amp(model, device, args.amp)
    environment = environment_record(device)
    command = shlex.join([sys.executable, *sys.argv])
    commit = git_commit()

    config = vars(args).copy()
    config.update({
        'prompt_type': prompt_type,
        'model': 'GLHRAB1' if args.stage == 'h1' else 'MeanPromptDQA',
        'aggregation': 'arithmetic_mean_patch_pre_softmax_logits',
        'loss': 'smooth_l1_huber_only',
        'selection_metric': 'val_raw_srocc',
        'visual_unfreeze': 'last_3_blocks_ln_post_proj',
        'text_encoder_frozen': True, 'logit_scale_frozen': True,
        'strict_deterministic': True,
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
        'train_rows': len(train_dataset), 'val_rows': len(val_loader.dataset),
        'data_order_manifest': str(Path(args.manifest_reference).resolve()),
        'data_order_manifest_sha256': manifest_hash,
        'initial_trainable_parameter_sha256': initial_trainable_hash,
        'official_checkpoint_audit': official_audit,
        'model_forward_arguments_used': ['I', 'coords'],
        'test_accessed': False,
    })
    print(
        f'{args.dataset} {args.stage}: train={len(train_dataset)} '
        f'val={len(val_loader.dataset)} steps={len(sampler)}; test not accessed')

    start_epoch, best_srocc, history = 0, -float('inf'), []
    if args.resume:
        restored = restore_training_state(
            args.resume, model, optimizer, scheduler, device)
        start_epoch = restored['start_epoch']
        best_srocc = restored['best_val_raw_srocc']
        history_path = output / 'history.json'
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding='utf-8'))
    best_path, last_path = output / 'best.pt', output / 'last.pt'
    for epoch in range(start_epoch, args.epochs):
        loader = make_train_loader(
            train_dataset, sampler, epoch, args.num_workers,
            device.type == 'cuda')
        train_metrics = train_epoch(
            model, loader, optimizer, scaler, device)
        scheduler.step()
        val_frame, val_metrics = validate(
            model, val_loader, device, normalization, last_path)
        val_srocc = val_metrics['raw_srocc']
        record = {
            'epoch': epoch, 'train': train_metrics,
            'val_raw_srocc': val_srocc,
            'val_raw_krocc_descriptive': val_metrics['raw_krocc'],
            'val_raw_plcc_descriptive': val_metrics['raw_plcc'],
            'learning_rates': [group['lr'] for group in optimizer.param_groups],
            'data_order_epoch': epoch,
        }
        history.append(record)
        write_json(output / 'history.json', history)
        print(json.dumps(record))
        payload = checkpoint_payload(
            model, optimizer, scheduler, epoch,
            max(best_srocc, val_srocc), args)
        torch.save(payload, last_path)
        if val_srocc > best_srocc:
            best_srocc = val_srocc
            torch.save(payload, best_path)
            val_frame['checkpoint'] = str(best_path)
            val_frame.to_csv(output / 'val_predictions_best.csv', index=False)

    best_epoch = best_history_record(history)['epoch']
    result = {
        'dataset': args.dataset, 'stage': args.stage,
        'git_commit': commit, 'command': command,
        'history': history, 'best_epoch': int(best_epoch),
        'best_val_raw_srocc': float(best_srocc),
        'best_checkpoint': str(best_path.resolve()),
        'best_checkpoint_sha256': sha256(best_path),
        'train_rows': len(train_dataset), 'val_rows': len(val_loader.dataset),
        'normalization': normalization,
        'steps_per_epoch': len(sampler),
        'image_presentations_per_epoch': len(train_dataset),
        'data_order_manifest_sha256': manifest_hash,
        'initial_trainable_parameter_sha256': initial_trainable_hash,
        'official_checkpoint_audit': official_audit,
        'environment': environment, 'precision': precision,
        'selection_metric': 'val_raw_srocc',
        'raw_rank_metrics_logistic_mapped': False,
        'test_accessed': False, 'test_csv_opened': False,
    }
    result_path = artifact / f'{args.stage}_result.json'
    write_json(result_path, result)
    print(json.dumps({
        'training_complete': True, 'dataset': args.dataset,
        'stage': args.stage, 'best_epoch': best_epoch,
        'best_val_raw_srocc': best_srocc,
        'result': str(result_path), 'test_accessed': False,
    }, indent=2))


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    run_training(args, resolve_device(args.device))


if __name__ == '__main__':
    main()
