import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from CalibratedLIQE import CalibratedLIQE
from ImageDataset_DQA import calibration_content_split, set_calibration_dataset
from local_artifact_calibrator import PromptInitializedCosineCalibrator
from train_hetero_dqa import environment_record, sha256, write_json


def metrics(raw, calibrated, label):
    out = {}
    for name, logits in (('raw', raw), ('c0b', calibrated)):
        pred = logits.argmax(-1).flatten()
        target = label.flatten()
        per = []
        confusion = torch.zeros(7, 7, dtype=torch.long)
        for truth, guess in zip(target, pred):
            confusion[truth, guess] += 1
        for cls in range(7):
            mask = target == cls
            per.append(float((pred[mask] == cls).float().mean()) if mask.any() else None)
        out[f'{name}_macro_accuracy'] = float(np.mean([x for x in per if x is not None]))
        out[f'{name}_per_class_accuracy'] = per
        out[f'{name}_confusion_matrix'] = confusion.tolist()
        out[f'{name}_ce'] = float(F.cross_entropy(logits.flatten(0, 1), target))
    out['macro_accuracy_gain'] = out['c0b_macro_accuracy'] - out['raw_macro_accuracy']
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-csv', required=True)
    p.add_argument('--image-root', required=True)
    p.add_argument('--liqe-ckpt', required=True)
    p.add_argument('--seed', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--test-after-selection', default='false')
    args = p.parse_args()
    if args.test_after_selection != 'false':
        raise ValueError('C0B never accesses test')
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    import pandas as pd
    frame = pd.read_csv(args.train_csv)
    mos = next(c for c in frame.columns if c.lower() == 'mos')
    norm = {'mos_min': float(frame[mos].min()), 'mos_max': float(frame[mos].max())}
    train_ids, holdout_ids = calibration_content_split(args.train_csv, args.seed)
    train_loader = set_calibration_dataset(
        args.train_csv, args.image_root, **norm, content_ids=train_ids,
        grid_size=2, train=True, deterministic=False, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed, pin_memory=device.type == 'cuda')
    holdout_loader = set_calibration_dataset(
        args.train_csv, args.image_root, **norm, content_ids=holdout_ids,
        grid_size=2, train=False, deterministic=True, instances_per_sample=4,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        pin_memory=device.type == 'cuda')
    backbone = CalibratedLIQE(device, args.liqe_ckpt).to(device)
    backbone.freeze_for_c0()
    if device.type == 'cuda':
        backbone.float()
    calibrator = PromptInitializedCosineCalibrator(
        backbone.artifact_text_features).to(device)
    opt = torch.optim.AdamW([
        {'params': [calibrator.prototypes, calibrator.bias], 'lr': 1e-3},
        {'params': [calibrator.log_temperature], 'lr': 1e-4},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    output = Path('outputs/phase5_calibrated/c0b/formal_seed20/SHRQ-Regular')
    output.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    initial = F.normalize(backbone.artifact_text_features, dim=-1).detach().cpu()
    for epoch in range(args.epochs):
        calibrator.train()
        losses = []
        for batch in train_loader:
            with torch.no_grad():
                feature, _, _, _ = backbone.local_artifact_outputs(batch['local_views'].to(device))
            logits = calibrator(feature)
            loss = F.cross_entropy(logits.flatten(0, 1), batch['artifact_label'].to(device).flatten())
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        scheduler.step()
        calibrator.eval(); raw_all=[]; cal_all=[]; labels=[]
        with torch.no_grad():
            for batch in holdout_loader:
                feature, raw, _, _ = backbone.local_artifact_outputs(batch['local_views'].to(device))
                raw_all.append(raw.cpu()); cal_all.append(calibrator(feature).cpu())
                labels.append(batch['artifact_label'])
        raw, cal, label = torch.cat(raw_all), torch.cat(cal_all), torch.cat(labels)
        record = {'epoch': epoch, 'train_ce': float(np.mean(losses)), **metrics(raw, cal, label)}
        history.append(record)
        if record['c0b_macro_accuracy'] > best:
            best = record['c0b_macro_accuracy']
            torch.save({'epoch': epoch, 'model_state_dict': calibrator.state_dict(),
                        'optimizer_state_dict': opt.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'config': vars(args)}, output / 'best.pt')
        torch.save({'epoch': epoch, 'model_state_dict': calibrator.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'config': vars(args)}, output / 'last.pt')
    state = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    calibrator.load_state_dict(state['model_state_dict'])
    with torch.no_grad():
        prototype_delta = float((F.normalize(calibrator.prototypes.cpu(), dim=-1) - initial).norm())
        first_raw, first_cal = raw, cal
    best_record = max(history, key=lambda x: x['c0b_macro_accuracy'])
    audit = {
        'test_accessed': False, 'content_split': {'train': sorted(train_ids),
        'holdout': sorted(holdout_ids), 'disjoint': not bool(train_ids & holdout_ids)},
        'instances': {'train': len(train_loader.dataset), 'holdout': len(holdout_loader.dataset),
        'holdout_instances_per_clean_sample': 4,
        'holdout_label_counts': torch.bincount(label.flatten(), minlength=7).tolist()},
        'history': history, 'best_epoch': state['epoch'], 'best': best_record,
        'temperature': float(calibrator.temperature().detach()),
        'prototype_delta_norm': prototype_delta,
        'bias_delta_norm': float(calibrator.bias.detach().norm()),
        'mean_abs_logit_change': float((first_cal-first_raw).abs().mean()),
        'max_abs_logit_change': float((first_cal-first_raw).abs().max()),
        'mean_abs_logit_change_ratio': float((first_cal-first_raw).abs().mean()/first_raw.abs().mean()),
        'top1_changed_count': int((first_cal.argmax(-1) != first_raw.argmax(-1)).sum()),
        'old_additive_c0': json.loads(Path(
            'artifacts/phase5_calibrated/c0_failure_audit.json').read_text())['holdout'],
        'gate_passed': bool(best_record['macro_accuracy_gain'] >= .05 and
            all(x not in (None, 0.0) for x in best_record['c0b_per_class_accuracy'])),
        'environment': environment_record(device), 'checkpoint_sha256': sha256(output/'best.pt'),
    }
    Path('artifacts/phase5_calibrated').mkdir(parents=True, exist_ok=True)
    write_json('artifacts/phase5_calibrated/c0b_scale_audit.json', audit)
    write_json(output/'history.json', history)
    write_json(output/'config.json', vars(args))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
