import argparse
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

# Must be set before any CUDA context is initialized for deterministic CuBLAS.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from DQA_Loss import HeteroDQALoss
from HeteroLIQE import A2RLIQE, HeteroLIQE, MeanPromptDQA
from ImageDataset_DQA import set_dqa_dataset
from dehaze_prompts import get_prompt_metadata
from dqa_metrics import compute_dqa_metrics


def parse_bool(value):
    normalized = str(value).strip().lower()
    if normalized == 'true':
        return True
    if normalized == 'false':
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def parse_args(argv=None):
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--config')
    known, _ = bootstrap.parse_known_args(argv)
    defaults = {}
    if known.config:
        loaded = yaml.safe_load(Path(known.config).read_text())
        if not isinstance(loaded, dict):
            raise ValueError('Config YAML must contain a mapping')
        defaults.update(loaded)

    parser = argparse.ArgumentParser(
        description='Train with validation-only selection or evaluate one frozen best checkpoint.')
    parser.add_argument('--config')
    parser.add_argument('--train-csv')
    parser.add_argument('--val-csv')
    parser.add_argument('--test-csv')
    parser.add_argument('--image-root')
    parser.add_argument('--dataset')
    parser.add_argument('--stage', choices=('b1', 'a1', 'a2', 'a2r', 'full'))
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--run-name', default='default')
    parser.add_argument('--output-root', default='outputs/hetero_dqa')
    parser.add_argument('--grid-size', type=int, choices=(2, 3), default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--liqe-ckpt')
    parser.add_argument('--teacher-ckpt')
    parser.add_argument('--lr-backbone', type=float, default=1e-6)
    parser.add_argument('--lr-head', type=float, default=1e-4)
    parser.add_argument('--rank-weight', type=float, default=0.15)
    parser.add_argument('--local-weight', type=float, default=0.25)
    parser.add_argument('--relation-weight', type=float, default=0.10)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--resume')
    parser.add_argument(
        '--test-after-selection', type=parse_bool, choices=(True, False),
        default=False, metavar='{true,false}',
        help='Default false: train/select on validation only. True: skip '
             'training and evaluate --best-checkpoint once on --test-csv.')
    parser.add_argument(
        '--best-checkpoint',
        help='Frozen best checkpoint required when --test-after-selection=true.')
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)

    if args.test_after_selection:
        required = ('test_csv', 'image_root', 'best_checkpoint')
    else:
        required = (
            'train_csv', 'val_csv', 'image_root', 'dataset', 'stage')
    missing = [name for name in required if not getattr(args, name)]
    if missing:
        parser.error(f"missing required arguments: {', '.join(missing)}")
    if not args.test_after_selection and args.best_checkpoint:
        parser.error('--best-checkpoint is only valid with test-after-selection=true')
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
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256(path):
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    def sanitize(item):
        if isinstance(item, dict):
            return {key: sanitize(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [sanitize(child) for child in item]
        if isinstance(item, np.generic):
            return sanitize(item.item())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    Path(path).write_text(
        json.dumps(sanitize(value), indent=2, ensure_ascii=True,
                   allow_nan=False) + '\n')


def resolve_device(requested):
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA requested but unavailable; falling back to CPU')
        return torch.device('cpu')
    return torch.device(requested)


def build_model(stage, device, checkpoint):
    if stage == 'b1':
        model = MeanPromptDQA(device, 'general', checkpoint)
    elif stage == 'a1':
        model = MeanPromptDQA(device, 'dehaze', checkpoint)
    elif stage == 'a2r':
        model = A2RLIQE(device, checkpoint)
    else:
        model = HeteroLIQE(device, checkpoint)
    model.freeze_backbone(last_n_blocks=3)
    return model


def optimizer_for(model, args):
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (backbone if name.startswith('model.') else head).append(parameter)
    groups = []
    if backbone:
        groups.append({
            'params': backbone, 'lr': args.lr_backbone, 'name': 'backbone'})
    if head:
        groups.append({'params': head, 'lr': args.lr_head, 'name': 'head'})
    if not groups:
        raise RuntimeError('No trainable parameters after freezing')
    return AdamW(groups, weight_decay=1e-3)


def configure_amp(model, device, requested_amp):
    """Use autocast, but never GradScale native FP16 parameter gradients.

    OpenAI CLIP converts CUDA weights to FP16. PyTorch GradScaler rejects
    unscaling FP16 gradients (``Attempting to unscale FP16 gradients``). The
    training path converts the student to FP32 before calling this helper;
    the native-FP16 branch remains a safe fallback for inference-only callers.
    """
    autocast_enabled = bool(requested_amp and device.type == 'cuda')
    native_fp16_trainable = any(
        parameter.requires_grad and parameter.dtype == torch.float16
        for parameter in model.parameters())
    grad_scaler_enabled = autocast_enabled and not native_fp16_trainable
    scaler = torch.amp.GradScaler(device.type, enabled=grad_scaler_enabled)
    return scaler, {
        'autocast_enabled': autocast_enabled,
        'grad_scaler_enabled': grad_scaler_enabled,
        'native_fp16_trainable_parameters': native_fp16_trainable,
    }


def raw_prediction(normalized, normalization):
    return normalized * (
        normalization['mos_max'] - normalization['mos_min']
    ) + normalization['mos_min']


def audit_train_val_membership(train_csv, val_csv):
    frames = {
        'train': pd.read_csv(train_csv),
        'val': pd.read_csv(val_csv),
    }
    report = {'counts': {key: len(value) for key, value in frames.items()}}
    report['train_val_intersection'] = {
        field: len(
            set(frames['train'][field].astype(str))
            & set(frames['val'][field].astype(str)))
        for field in ('image_path', 'content_id')}
    print('train/val audit:', json.dumps(report, sort_keys=True))
    if any(report['train_val_intersection'].values()):
        raise ValueError('Train/validation membership audit failed')
    return report


def predict(model, loader, device, normalization, split, checkpoint):
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch['I'].to(device), batch['coords'].to(device))
            prediction = raw_prediction(
                output['quality'].float().cpu().numpy(), normalization)
            for index, value in enumerate(prediction):
                rows.append({
                    'image_path': batch['image_path'][index],
                    'raw_mos': float(batch['raw_mos'][index]),
                    'prediction': float(value),
                    'content_id': batch['content_id'][index],
                    'algorithm_id': batch['algorithm_id'][index],
                    'dataset': batch['dataset'][index],
                    'split': split,
                    'checkpoint': str(checkpoint),
                })
    return pd.DataFrame(rows)


def train_epoch(model, loader, optimizer, scaler, device, args, teacher):
    model.train()
    if teacher is not None:
        teacher.eval()
    criterion = HeteroDQALoss(
        args.rank_weight, args.local_weight, args.relation_weight)
    totals = []
    amp_enabled = scaler.is_enabled()
    for batch in loader:
        images = batch['I'].to(device)
        coords = batch['coords'].to(device)
        target = batch['mos'].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
                device_type=device.type, enabled=amp_enabled):
            clean_output = model(images, coords)
            if args.stage in ('b1', 'a1', 'a2r'):
                loss = F.smooth_l1_loss(clean_output['quality'], target)
                loss_items = {'total': loss.detach(), 'mos': loss.detach()}
            elif args.stage == 'a2':
                loss, loss_items = criterion(clean_output, target)
            else:
                hetero_output = model(batch['I_hetero'].to(device), coords)
                with torch.no_grad():
                    teacher_affinity = teacher(
                        images, coords)['region_affinity']
                loss, loss_items = criterion(
                    clean_output, target, hetero_output,
                    batch['artifact_label'].to(device), teacher_affinity)
        if not torch.isfinite(loss):
            diagnostics = {
                key: float(value) for key, value in loss_items.items()}
            raise FloatingPointError(
                f'Non-finite training loss at stage={args.stage}: '
                f'{diagnostics}')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        totals.append({
            key: float(value) for key, value in loss_items.items()})
    return {
        key: float(np.mean([row.get(key, 0.0) for row in totals]))
        for key in sorted({key for row in totals for key in row})}


def checkpoint_payload(model, optimizer, scheduler, epoch, best_srocc, args):
    return {
        'epoch': epoch,
        'best_val_raw_srocc': best_srocc,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': vars(args),
    }


def restore_training_state(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    incompatible = model.load_state_dict(
        checkpoint['model_state_dict'], strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f'Resume model mismatch: missing={incompatible.missing_keys}, '
            f'unexpected={incompatible.unexpected_keys}')
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return {
        'start_epoch': int(checkpoint['epoch']) + 1,
        'best_val_raw_srocc': float(checkpoint['best_val_raw_srocc']),
    }


def environment_record(device):
    try:
        freeze = subprocess.run(
            [os.sys.executable, '-m', 'pip', 'freeze'],
            check=True, capture_output=True, text=True).stdout.splitlines()
    except Exception as error:
        freeze = [f'pip freeze failed: {error}']
    try:
        gpu_result = subprocess.run(
            ['nvidia-smi'], check=False, capture_output=True, text=True)
        gpu = (gpu_result.stdout + gpu_result.stderr).strip()
    except Exception as error:
        gpu = f'nvidia-smi failed: {error}'
    return {
        'python': os.sys.version,
        'torch': torch.__version__,
        'torch_cuda': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(),
        'device': str(device),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'pip_freeze': freeze,
        'nvidia_smi': gpu,
    }


def strict_load_selected_checkpoint(model, checkpoint):
    incompatible = model.load_state_dict(
        checkpoint['model_state_dict'], strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f'Best checkpoint mismatch: missing={incompatible.missing_keys}, '
            f'unexpected={incompatible.unexpected_keys}')


def run_test_after_selection(args, device):
    best_path = Path(args.best_checkpoint).resolve()
    checkpoint = torch.load(
        best_path, map_location=device, weights_only=False)
    checkpoint_config = checkpoint.get('config', {})
    stage = args.stage or checkpoint_config.get('stage')
    if stage not in ('b1', 'a1', 'a2', 'a2r', 'full'):
        raise ValueError('Cannot infer stage from the selected checkpoint')
    normalization_path = best_path.parent / 'normalization.json'
    if not normalization_path.is_file():
        raise FileNotFoundError(
            f'Selected checkpoint normalization not found: {normalization_path}')
    normalization = json.loads(normalization_path.read_text())

    model = build_model(stage, device, best_path).to(device)
    strict_load_selected_checkpoint(model, checkpoint)
    loader = set_dqa_dataset(
        args.test_csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=args.grid_size, train=False,
        heterogeneous=False, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    source_rows = len(loader.dataset)
    frame = predict(
        model, loader, device, normalization, 'test', best_path)
    output = best_path.parent
    frame.to_csv(output / 'test_predictions.csv', index=False)
    metrics = compute_dqa_metrics(frame['raw_mos'], frame['prediction'])
    metrics.update({
        'test_evaluated_after_best_selection': True,
        'stage': stage,
        'checkpoint': str(best_path),
        'checkpoint_sha256': sha256(best_path),
        'normalization': str(normalization_path.resolve()),
        'source_rows': int(source_rows),
        'evaluated_rows': int(len(frame)),
    })
    write_json(output / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2, allow_nan=True))


def run_training(args, device):
    if args.stage == 'full' and not args.liqe_ckpt:
        raise ValueError('--liqe-ckpt A2 checkpoint is required for full stage')
    if args.stage == 'full' and not args.teacher_ckpt:
        raise ValueError('--teacher-ckpt is required for full stage')

    output = (
        Path(args.output_root) / args.stage / args.run_name
        / f'seed_{args.seed}' / args.dataset)
    output.mkdir(parents=True, exist_ok=True)
    train_frame = pd.read_csv(args.train_csv)
    mos_column = next(
        column for column in train_frame.columns if column.lower() == 'mos')
    normalization = {
        'mos_min': float(train_frame[mos_column].min()),
        'mos_max': float(train_frame[mos_column].max()),
        'source': str(Path(args.train_csv).resolve()),
    }
    write_json(output / 'normalization.json', normalization)
    write_json(output / 'config.json', vars(args))
    write_json(output / 'environment.json', environment_record(device))
    prompt_metadata = (
        {'quality_levels': ['bad', 'poor', 'fair', 'good', 'perfect'],
         'templates': ['a photo with {quality} quality']}
        if args.stage == 'b1' else get_prompt_metadata())
    write_json(output / 'prompt_metadata.json', prompt_metadata)
    write_json(output / 'checkpoint_hashes.json', {
        'liqe_ckpt': {'path': args.liqe_ckpt, 'sha256': sha256(args.liqe_ckpt)},
        'teacher_ckpt': {
            'path': args.teacher_ckpt, 'sha256': sha256(args.teacher_ckpt)}})
    split_audit = audit_train_val_membership(args.train_csv, args.val_csv)
    write_json(output / 'split_audit.json', split_audit)

    loader_args = dict(
        img_dir=args.image_root, mos_min=normalization['mos_min'],
        mos_max=normalization['mos_max'], grid_size=args.grid_size,
        batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, pin_memory=device.type == 'cuda')
    train_loader = set_dqa_dataset(
        args.train_csv, train=True, heterogeneous=args.stage == 'full',
        **loader_args)
    val_loader = set_dqa_dataset(
        args.val_csv, train=False, heterogeneous=False, **loader_args)
    print(
        f'samples train={len(train_loader.dataset)} '
        f'val={len(val_loader.dataset)}; test not accessed')

    model = build_model(args.stage, device, args.liqe_ckpt).to(device)
    if device.type == 'cuda':
        # FP32 optimizer parameters keep AdamW moments/epsilon numerically
        # stable; autocast below still provides mixed-precision execution.
        model.float()
    teacher = None
    if args.stage == 'full':
        teacher = HeteroLIQE(device, args.teacher_ckpt).to(device)
        for parameter in teacher.parameters():
            parameter.requires_grad = False
    optimizer = optimizer_for(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler, precision = configure_amp(model, device, args.amp)
    print('precision:', json.dumps(precision, sort_keys=True))
    start_epoch, best_srocc, history = 0, -float('inf'), []
    if args.resume:
        restored = restore_training_state(
            args.resume, model, optimizer, scheduler, device)
        start_epoch = restored['start_epoch']
        best_srocc = restored['best_val_raw_srocc']
        history_path = output / 'history.json'
        if history_path.is_file():
            history = json.loads(history_path.read_text())

    for epoch in range(start_epoch, args.epochs):
        losses = train_epoch(
            model, train_loader, optimizer, scaler, device, args, teacher)
        scheduler.step()
        last_path = output / 'last.pt'
        val_frame = predict(
            model, val_loader, device, normalization, 'val', last_path)
        val_srocc = float(spearmanr(
            val_frame['raw_mos'], val_frame['prediction']).statistic)
        record = {
            'epoch': epoch,
            'train': losses,
            'val_raw_srocc': val_srocc if np.isfinite(val_srocc) else None,
            'learning_rates': [
                group['lr'] for group in optimizer.param_groups],
        }
        history.append(record)
        write_json(output / 'history.json', history)
        print(json.dumps(record, allow_nan=True))
        if np.isfinite(val_srocc) and val_srocc > best_srocc:
            best_srocc = val_srocc
            best_path = output / 'best.pt'
            torch.save(checkpoint_payload(
                model, optimizer, scheduler, epoch, best_srocc, args), best_path)
            val_frame['checkpoint'] = str(best_path)
            val_frame.to_csv(output / 'val_predictions_best.csv', index=False)
        torch.save(checkpoint_payload(
            model, optimizer, scheduler, epoch, best_srocc, args), last_path)

    print(json.dumps({
        'training_complete': True,
        'test_accessed': False,
        'precision': precision,
        'best_val_raw_srocc': (
            best_srocc if np.isfinite(best_srocc) else None),
    }))


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    if args.test_after_selection:
        run_test_after_selection(args, device)
    else:
        run_training(args, device)


if __name__ == '__main__':
    main()
