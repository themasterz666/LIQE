#!/usr/bin/env python
import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image


def read_split(path):
    frame = pd.read_csv(path)
    columns = {str(column).lower(): column for column in frame.columns}
    required = {'image_path', 'content_id'}
    if not required.issubset(columns):
        raise ValueError(f'{path} lacks required columns {sorted(required)}')
    return frame.rename(columns={value: key for key, value in columns.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--val-csv', required=True)
    parser.add_argument('--test-csv', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--json-out')
    args = parser.parse_args()

    frames = {
        split: read_split(path) for split, path in (
            ('train', args.train_csv), ('val', args.val_csv),
            ('test', args.test_csv))}
    report = {'counts': {key: len(value) for key, value in frames.items()}}
    report['duplicates'] = {
        split: {
            'image_path': int(frame['image_path'].duplicated().sum()),
            'content_id_rows': int(frame['content_id'].duplicated().sum()),
        } for split, frame in frames.items()}
    report['intersections'] = {}
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        report['intersections'][f'{left}_{right}'] = {
            field: sorted(
                set(frames[left][field].astype(str))
                & set(frames[right][field].astype(str)))
            for field in ('image_path', 'content_id')}

    root = Path(args.image_root)
    missing, decode_errors = [], []
    for split, frame in frames.items():
        for relative in frame['image_path'].astype(str):
            path = Path(relative)
            path = path if path.is_absolute() else root / path
            if not path.is_file():
                missing.append({'split': split, 'image_path': str(path)})
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as error:
                decode_errors.append({
                    'split': split, 'image_path': str(path),
                    'error': f'{type(error).__name__}: {error}'})
    report['missing'] = missing
    report['decode_errors'] = decode_errors
    report['passed'] = (
        not missing and not decode_errors
        and all(not values['image_path'] and not values['content_id']
                for values in report['intersections'].values())
        and all(not values['image_path']
                for values in report['duplicates'].values()))
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if args.json_out:
        output = Path(args.json_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + '\n')
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
