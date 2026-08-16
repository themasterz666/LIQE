"""Train C1/C2 from the frozen deterministic C0B calibrator, train/val only."""

import argparse
import hashlib
import json
import os
import random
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

from CalibratedLIQE import C0BGuidedLIQE
from Calibrated_Loss import CalibratedDQALoss
from ImageDataset_DQA import set_dqa_dataset
from train_hetero_dqa import configure_amp, environment_record, sha256, write_json


def args_parser(argv=None):
    parser = argparse.ArgumentParser(
        description='C1/C2 C0B-guided A1 calibration; train/val only.')
    parser.add_argument('--stage', choices=('c1', 'c2'), required=True)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--val-csv', required=True)
    # Accepted for the protocol isolation regression test, never opened.
    parser.add_argument('--test-csv')
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--grid-size', type=int, choices=(2, 3), default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--liqe-ckpt', required=True)
    parser.add_argument('--c0b-checkpoint', required=True)
    parser.add_argument('--c0b-audit', required=True)
    parser.add_argument('--c0b-manifest', required=True)
    parser.add_argument('--normalization', required=True)
    parser.add_argument('--lr-backbone', type=float, default=1e-6)
    parser.add_argument('--lr-calibrator', type=float, default=1e-5)
    parser.add_argument('--lr-temperature', type=float, default=1e-5)
    parser.add_argument('--lr-stats', type=float, default=1e-4)
    parser.add_argument('--ce-weight', type=float, default=0.02)
    parser.add_argument('--stats-weight', type=float, default=1e-3)
    parser.add_argument('--rank-weight', type=float, default=0.0)
    parser.add_argument('--relation-weight', type=float, default=0.0)
    parser.add_argument('--output-root', default='outputs/phase5_calibrated')
    parser.add_argument('--run-name', default='formal_seed20')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--resume')
    parser.add_argument('--test-after-selection', default='false')
    args = parser.parse_args(argv)
    if str(args.test_after_selection).lower() != 'false':
        parser.error('C1/C2 are train/val-only; test-after-selection must be false')
    if args.rank_weight != 0 or args.relation_weight != 0:
        parser.error('C1/C2 require rank_weight=0 and relation_weight=0')
    if args.grid_size != 2:
        parser.error('Phase 5C first pass requires A1-comparable grid_size=2')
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
        return torch.device('cpu')
    return torch.device(value)


def read_normalization(path, train_csv):
    normalization = json.loads(Path(path).read_text(encoding='utf-8'))
    source = str(Path(train_csv).resolve())
    if normalization.get('source') != source:
        raise ValueError('Normalization source does not match train CSV')
    return normalization


def state_hash(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode('utf-8'))
        value = state[key].detach().cpu().contiguous()
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def optimizer_for(model, args):
    groups = []
    backbone = [p for name, p in model.named_parameters()
                if p.requires_grad and name.startswith('model.')]
    if backbone:
        groups.append({'name': 'visual_last_three_blocks_ln_proj',
                       'params': backbone, 'lr': args.lr_backbone})
    groups.append({'name': 'c0b_prototype_bias', 'params': [
        model.artifact_calibrator.prototypes,
        model.artifact_calibrator.bias], 'lr': args.lr_calibrator})
    groups.append({'name': 'c0b_temperature', 'params': [
        model.artifact_calibrator.log_temperature], 'lr': args.lr_temperature})
    if args.stage == 'c2':
        groups.append({'name': 'spatial_scalars', 'params': [
            model.alpha_mu, model.alpha_sigma, model.alpha_edge],
            'lr': args.lr_stats})
    return AdamW(groups, weight_decay=1e-3)


def checkpoint_payload(model, optimizer, scheduler, epoch, best, args):
    return {
        'epoch': epoch,
        'best_val_raw_srocc': best,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': vars(args),
    }


def restore_training_state(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    incompatible = model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError('Resume checkpoint model key mismatch')
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return int(checkpoint['epoch']) + 1, float(checkpoint['best_val_raw_srocc'])


def validate(model, loader, device, normalization):
    model.eval()
    rows, stat_rows = [], []
    with torch.no_grad():
        for batch in loader:
            output = model(batch['I'].to(device), batch['coords'].to(device))
            quality = output['quality'].float().cpu()
            base_quality = output['base_quality'].float().cpu()
            scale = normalization['mos_max'] - normalization['mos_min']
            offset = normalization['mos_min']
            prediction = quality * scale + offset
            base_prediction = base_quality * scale + offset
            for index in range(len(prediction)):
                rows.append({
                    'image_path': batch['image_path'][index],
                    'raw_mos': float(batch['raw_mos'][index]),
                    'prediction': float(prediction[index]),
                    'base_prediction': float(base_prediction[index]),
                    'base_quality': float(base_quality[index]),
                    'delta_quality': float(output['delta_quality'][index].cpu()),
                    'mu': float(output['mu'][index].cpu()),
                    'sigma': float(output['sigma'][index].cpu()),
                    'edge': float(output['edge'][index].cpu()),
                    'content_id': batch['content_id'][index],
                    'algorithm_id': batch['algorithm_id'][index],
                    'dataset': batch['dataset'][index],
                    'split': 'val',
                })
            stat_rows.append(torch.stack([
                base_quality,
                quality,
                output['delta_quality'].float().cpu(),
                output['mu'].float().cpu(),
                output['sigma'].float().cpu(),
                output['edge'].float().cpu(),
            ], dim=1))
    frame = pd.DataFrame(rows)
    statistic = torch.cat(stat_rows)
    names = ('base_quality', 'quality', 'delta_quality', 'mu', 'sigma', 'edge')
    stats = {
        name: {'mean': float(statistic[:, index].mean()),
               'std': float(statistic[:, index].std(unbiased=False))}
        for index, name in enumerate(names)}
    srocc = float(spearmanr(frame['raw_mos'], frame['prediction']).statistic)
    return frame, srocc, stats


def audit_c0b(args, manifest, c0b_audit):
    checkpoint_sha = sha256(args.c0b_checkpoint)
    if c0b_audit.get('checkpoint_sha256') != checkpoint_sha:
        raise ValueError('C0B checkpoint SHA does not match independent audit')
    if not c0b_audit.get('test_accessed') is False:
        raise ValueError('C0B audit is not marked test_accessed=false')
    if c0b_audit.get('metrics', {}).get('macro_accuracy_gain', -1) < 0.05:
        raise ValueError('C0B gate is not passed')
    if any(value == 0 for value in c0b_audit['metrics']['calibrated']['per_class_accuracy']):
        raise ValueError('C0B per-class gate is not passed')
    if manifest['source_train_csv']['sha256'] != sha256(args.train_csv):
        raise ValueError('C0B manifest does not match train CSV')
    return {
        'checkpoint': str(Path(args.c0b_checkpoint).resolve()),
        'checkpoint_sha256': checkpoint_sha,
        'audit': str(Path(args.c0b_audit).resolve()),
        'manifest': str(Path(args.c0b_manifest).resolve()),
        'manifest_sha256': sha256(args.c0b_manifest),
        'best_epoch': c0b_audit.get('checkpoint_epoch'),
    }


def train(args):
    set_seed(args.seed)
    device = resolve_device(args.device)
    output = (Path(args.output_root) / args.stage / args.run_name /
              f'seed_{args.seed}' / args.dataset)
    if args.resume is None and any((output / name).exists()
                                   for name in ('best.pt', 'last.pt')):
        raise FileExistsError(f'Refusing to overwrite existing run: {output}')
    output.mkdir(parents=True, exist_ok=True)
    normalization = read_normalization(args.normalization, args.train_csv)
    manifest = json.loads(Path(args.c0b_manifest).read_text(encoding='utf-8'))
    c0b_audit = json.loads(Path(args.c0b_audit).read_text(encoding='utf-8'))
    c0b_provenance = audit_c0b(args, manifest, c0b_audit)
    model = C0BGuidedLIQE(
        device, args.liqe_ckpt, args.c0b_checkpoint,
        use_spatial_stats=args.stage == 'c2').to(device)
    model.freeze_for_dqa(args.stage == 'c2')
    if device.type == 'cuda':
        model.float()
    initial_calibrator_hash = state_hash(model.artifact_calibrator.state_dict())
    initial_c0b_state = {
        key: value.detach().cpu().clone()
        for key, value in model.artifact_calibrator.state_dict().items()}
    c0b_checkpoint_state = torch.load(
        args.c0b_checkpoint, map_location='cpu', weights_only=False)['model_state_dict']
    initial_loaded_equal = all(
        torch.equal(initial_c0b_state[key], c0b_checkpoint_state[key].detach().cpu())
        for key in initial_c0b_state)
    optimizer = optimizer_for(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler, precision = configure_amp(model, device, args.amp)
    train_loader = set_dqa_dataset(
        args.train_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=args.grid_size, train=True,
        heterogeneous=True, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    val_loader = set_dqa_dataset(
        args.val_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=args.grid_size, train=False,
        heterogeneous=False, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    config = {
        **vars(args), 'test_accessed': False,
        'c0b_provenance': c0b_provenance,
        'c0b_initial_calibrator_state_hash': initial_calibrator_hash,
        'optimizer_parameter_groups': [
            {'name': group['name'], 'lr': group['lr'],
             'parameter_count': sum(parameter.numel() for parameter in group['params'])}
            for group in optimizer.param_groups],
        'loss_protocol': {
            'huber_weight': 1.0, 'ce_weight': args.ce_weight,
            'stats_weight': args.stats_weight if args.stage == 'c2' else 0.0,
            'rank_weight': 0.0, 'relation_weight': 0.0,
            'hetero_mos_loss': False, 'teacher': False,
        },
        'determinism': {
            'python_random': True, 'numpy': True, 'torch': True,
            'torch_cuda': torch.cuda.is_available(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        },
    }
    write_json(output / 'config.json', config)
    write_json(output / 'normalization.json', normalization)
    write_json(output / 'environment.json', environment_record(device))
    criterion = CalibratedDQALoss(args.ce_weight, args.stats_weight)
    start_epoch, best = 0, -float('inf')
    if args.resume:
        start_epoch, best = restore_training_state(
            args.resume, model, optimizer, scheduler, device)
    history = []
    best_epoch = None
    best_stats = None
    best_alpha = None
    for epoch in range(start_epoch, args.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            clean = batch['I'].to(device)
            coords = batch['coords'].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type,
                                    enabled=precision['autocast_enabled']):
                clean_output = model(clean, coords)
                hetero = model.local_artifact_outputs(
                    batch['I_hetero'][:, 1:].to(device))
                hetero_output = {'calibrated_artifact_logits': hetero[2]}
                loss, values = criterion(
                    clean_output, batch['mos'].to(device), hetero_output,
                    batch['artifact_label'].to(device), args.stage == 'c2')
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {args.stage} loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append({key: float(value) for key, value in values.items()})
        scheduler.step()
        frame, val_srocc, stats = validate(
            model, val_loader, device, normalization)
        record = {
            'epoch': epoch,
            'train_loss': {key: float(np.mean([row[key] for row in losses]))
                           for key in losses[0]},
            'val_raw_srocc': val_srocc,
            'val_statistics': stats,
            'alpha': {
                key: float(getattr(model, key).detach())
                for key in ('alpha_mu', 'alpha_sigma', 'alpha_edge')},
            'alpha_tanh': {
                key: float(torch.tanh(getattr(model, key)).detach())
                for key in ('alpha_mu', 'alpha_sigma', 'alpha_edge')},
        }
        history.append(record)
        # Persist selection evidence before serializing the large optimizer state.
        write_json(output / 'history.json', history)
        if np.isfinite(val_srocc) and val_srocc > best:
            best = val_srocc
            best_epoch = epoch
            best_stats = stats
            best_alpha = {
                key: float(getattr(model, key).detach())
                for key in ('alpha_mu', 'alpha_sigma', 'alpha_edge')}
            torch.save(checkpoint_payload(
                model, optimizer, scheduler, epoch, best, args), output / 'best.pt')
            frame.to_csv(output / 'val_predictions_best.csv', index=False)
    torch.save(checkpoint_payload(
        model, optimizer, scheduler, args.epochs - 1, best, args), output / 'last.pt')
    if best_epoch is None:
        raise RuntimeError('No finite validation SROCC was observed')
    final_state_hash = state_hash(model.artifact_calibrator.state_dict())
    test_named_files = sorted(str(path) for path in output.rglob('*')
                              if path.is_file() and 'test' in path.name.lower())
    report = {
        'test_accessed': False,
        'test_file_audit': {
            'test_csv_argument_present': bool(args.test_csv),
            'test_csv_opened': False,
            'test_named_output_files': test_named_files,
        },
        'stage': args.stage,
        'command': ' '.join(sys.argv),
        'train_csv': str(Path(args.train_csv).resolve()),
        'val_csv': str(Path(args.val_csv).resolve()),
        'normalization': normalization,
        'c0b_provenance': c0b_provenance,
        'c0b_initial_calibrator_state_hash': initial_calibrator_hash,
        'final_calibrator_state_hash': final_state_hash,
        'c0b_initial_state_equal_to_loaded': initial_loaded_equal,
        'history': history,
        'best_epoch': int(best_epoch),
        'best_val_raw_srocc': float(best),
        'best_checkpoint': str((output / 'best.pt').resolve()),
        'best_checkpoint_sha256': sha256(output / 'best.pt'),
        'best_val_statistics': best_stats,
        'loss_weights': config['loss_protocol'],
        'alpha': best_alpha,
        'environment': environment_record(device),
        'git_commit': subprocess.run(
            ['git', 'rev-parse', 'HEAD'], check=True,
            capture_output=True, text=True).stdout.strip(),
    }
    artifact = Path(f'artifacts/phase5_calibrated/{args.stage}_result.json')
    artifact.parent.mkdir(parents=True, exist_ok=True)
    write_json(artifact, report)
    return report


def main(argv=None):
    args = args_parser(argv)
    report = train(args)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
