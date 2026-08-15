#!/usr/bin/env python
"""Paired bootstrap comparison of two best validation prediction CSV files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


AUDIT_COLUMNS = ['image_path', 'raw_mos', 'content_id']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--a1-csv', required=True)
    parser.add_argument('--a2r-csv', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--left-label', default='A1')
    parser.add_argument('--right-label', default='A2R')
    args = parser.parse_args()
    a1 = pd.read_csv(args.a1_csv)
    a2r = pd.read_csv(args.a2r_csv)
    missing = {
        'a1': [column for column in AUDIT_COLUMNS + ['prediction']
               if column not in a1],
        'a2r': [column for column in AUDIT_COLUMNS + ['prediction']
                if column not in a2r],
    }
    if any(missing.values()):
        raise ValueError(f'Missing required prediction columns: {missing}')
    audits = {
        column: a1[column].equals(a2r[column]) for column in AUDIT_COLUMNS}
    same_length = len(a1) == len(a2r)
    if not same_length or not all(audits.values()):
        raise ValueError(
            f'Paired validation CSV audit failed: length={same_length}, '
            f'columns={audits}')

    target = a1['raw_mos'].to_numpy(dtype=float)
    a1_prediction = a1['prediction'].to_numpy(dtype=float)
    a2r_prediction = a2r['prediction'].to_numpy(dtype=float)
    a1_srocc = float(spearmanr(target, a1_prediction).statistic)
    a2r_srocc = float(spearmanr(target, a2r_prediction).statistic)
    observed = a2r_srocc - a1_srocc
    rng = np.random.default_rng(args.seed)
    differences = []
    n = len(target)
    attempts = 0
    while len(differences) < args.samples:
        attempts += 1
        if attempts > args.samples * 10:
            raise RuntimeError('Too many non-finite paired bootstrap draws')
        index = rng.integers(0, n, size=n)
        difference = (
            spearmanr(target[index], a2r_prediction[index]).statistic
            - spearmanr(target[index], a1_prediction[index]).statistic)
        if np.isfinite(difference):
            differences.append(float(difference))
    low, high = np.percentile(differences, [2.5, 97.5])
    report = {
        'test_accessed': False,
        'test_csv_opened': False,
        'left_label': args.left_label,
        'right_label': args.right_label,
        'a1_csv': str(Path(args.a1_csv)),
        'a2r_csv': str(Path(args.a2r_csv)),
        'csv_audit': {
            'same_length': same_length,
            'same_image_path_order': audits['image_path'],
            'same_raw_mos_order': audits['raw_mos'],
            'same_content_id_order': audits['content_id'],
            'rows': n,
        },
        'a1_raw_srocc': a1_srocc,
        'a2r_raw_srocc': a2r_srocc,
        'raw_srocc_difference_a2r_minus_a1': observed,
        'raw_srocc_difference_right_minus_left': observed,
        'bootstrap': {
            'seed': args.seed,
            'samples': args.samples,
            'draw_attempts': attempts,
            'percentile_95_ci': [float(low), float(high)],
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
