#!/usr/bin/env python
"""Read-only Phase 7 audit of the four frozen train/validation splits."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'artifacts/phase7_cross_database/pre_audit.json'
SPLITS = {
    'DHQ': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ',
    },
    'SHRQ-Aerial': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial',
    },
    'exBeDDE': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE',
    },
    'IVCDehazing': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing',
    },
}
REQUIRED = ('image_path', 'mos', 'content_id', 'algorithm_id', 'dataset')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit_csv(path, image_root):
    path = Path(path).resolve()
    frame = pd.read_csv(path, dtype={'content_id': str})
    missing_columns = [column for column in REQUIRED if column not in frame]
    report = {
        'absolute_path': str(path),
        'sha256': sha256(path),
        'header': [str(column) for column in frame.columns],
        'rows': int(len(frame)),
        'missing_required_columns': missing_columns,
    }
    if missing_columns:
        report['passed'] = False
        return report, frame
    mos = pd.to_numeric(frame['mos'], errors='coerce').to_numpy(dtype=float)
    finite = bool(np.isfinite(mos).all())
    duplicate_count = int(frame['image_path'].astype(str).duplicated().sum())
    missing_images, decode_errors = [], []
    for value in frame['image_path'].astype(str):
        image_path = Path(value)
        if not image_path.is_absolute():
            image_path = Path(image_root) / image_path
        if not image_path.is_file():
            missing_images.append(str(image_path.resolve()))
            continue
        try:
            with Image.open(image_path) as image:
                image.convert('RGB').load()
        except Exception as error:
            decode_errors.append({'path': str(image_path.resolve()),
                                  'error': repr(error)})
    report.update({
        'mos_finite': finite,
        'mos_min': float(np.min(mos)) if finite and len(mos) else None,
        'mos_max': float(np.max(mos)) if finite and len(mos) else None,
        'duplicate_image_path_count': duplicate_count,
        'missing_image_count': len(missing_images),
        'missing_images': missing_images,
        'decode_error_count': len(decode_errors),
        'decode_errors': decode_errors,
        'field_usage': {
            'dataset': 'audit_only',
            'content_id': 'audit_only',
            'algorithm_id': 'audit_only',
            'model_forward': ['I', 'coords'],
        },
    })
    report['passed'] = bool(
        finite and not duplicate_count and not missing_images and not decode_errors)
    return report, frame


def main():
    datasets = {}
    passed = True
    for dataset, paths in SPLITS.items():
        train, train_frame = audit_csv(paths['train'], paths['image_root'])
        val, val_frame = audit_csv(paths['val'], paths['image_root'])
        intersections = {}
        if not train['missing_required_columns'] and not val['missing_required_columns']:
            for field in ('image_path', 'content_id'):
                values = (set(train_frame[field].astype(str))
                          & set(val_frame[field].astype(str)))
                intersections[field] = {
                    'count': len(values), 'values': sorted(values)}
        split_passed = bool(
            train['passed'] and val['passed']
            and all(value['count'] == 0 for value in intersections.values()))
        normalization = {
            'mos_min': train['mos_min'],
            'mos_max': train['mos_max'],
            'source': train['absolute_path'],
            'source_sha256': train['sha256'],
            'val_reuses_train_normalization': True,
        }
        datasets[dataset] = {
            'image_root': str(Path(paths['image_root']).resolve()),
            'train': train,
            'val': val,
            'train_val_intersection': intersections,
            'normalization': normalization,
            'content_disjoint': split_passed,
            'passed': split_passed,
            'test_accessed': False,
        }
        passed = passed and split_passed
    report = {
        'phase': 'phase7_cross_database',
        'scope': 'four fixed train/validation splits only',
        'datasets': datasets,
        'all_datasets_passed': passed,
        'normalization_policy': 'per-dataset train MOS min/max only',
        'metadata_forwarded_to_model': False,
        'test_accessed': False,
        'test_paths_inspected': False,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit('Phase 7 pre-audit failed; GPU training is blocked')


if __name__ == '__main__':
    main()
