#!/usr/bin/env python
"""Create per-database and cross-database Phase 7 validation reports."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('DHQ', 'SHRQ-Aerial', 'exBeDDE', 'IVCDehazing')
AUDIT_COLUMNS = ('image_path', 'raw_mos', 'content_id')
FROZEN_SHRQ = {
    'dataset': 'SHRQ-Regular',
    'b1_best_val_raw_srocc': 0.8247800587,
    'a1_best_val_raw_srocc': 0.8695014663,
    'a1_minus_b1': 0.0447214076,
    'status': 'frozen_reference_not_rerun',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rank_metrics(target, prediction):
    return {
        'raw_srocc': float(spearmanr(target, prediction).statistic),
        'raw_krocc': float(kendalltau(target, prediction).statistic),
        'raw_plcc': float(pearsonr(target, prediction).statistic),
    }


def draw_difference(target, b1, a1, rng, redraws):
    while True:
        index = rng.integers(0, len(target), size=len(target))
        b1_value = spearmanr(target[index], b1[index]).statistic
        a1_value = spearmanr(target[index], a1[index]).statistic
        difference = a1_value - b1_value
        if np.isfinite(difference):
            return float(difference)
        redraws[0] += 1


def paired_report(dataset, samples, seed):
    run_root = ROOT / 'outputs/phase7_cross_database' / dataset
    b1_csv = run_root / 'b1/formal_seed20/seed_20/val_predictions_best.csv'
    a1_csv = run_root / 'a1/formal_seed20/seed_20/val_predictions_best.csv'
    b1_frame, a1_frame = pd.read_csv(b1_csv), pd.read_csv(a1_csv)
    audit = {
        column: b1_frame[column].equals(a1_frame[column])
        for column in AUDIT_COLUMNS}
    if len(b1_frame) != len(a1_frame) or not all(audit.values()):
        raise ValueError(f'{dataset}: paired validation row audit failed: {audit}')
    target = b1_frame['raw_mos'].to_numpy(dtype=float)
    b1_prediction = b1_frame['prediction'].to_numpy(dtype=float)
    a1_prediction = a1_frame['prediction'].to_numpy(dtype=float)
    b1_metrics = rank_metrics(target, b1_prediction)
    a1_metrics = rank_metrics(target, a1_prediction)
    difference = a1_metrics['raw_srocc'] - b1_metrics['raw_srocc']
    rng = np.random.default_rng(seed)
    redraws = [0]
    draws = [draw_difference(
        target, b1_prediction, a1_prediction, rng, redraws)
        for _ in range(samples)]
    ci = np.percentile(draws, [2.5, 97.5]).tolist()
    report = {
        'dataset': dataset,
        'b1_csv': str(b1_csv.resolve()), 'a1_csv': str(a1_csv.resolve()),
        'csv_audit': {
            'rows': len(b1_frame),
            'same_image_path_order': audit['image_path'],
            'same_raw_mos_order': audit['raw_mos'],
            'same_content_id_order': audit['content_id'],
        },
        'b1_raw_metrics': b1_metrics, 'a1_raw_metrics': a1_metrics,
        'a1_minus_b1_raw_srocc': difference,
        'bootstrap': {
            'seed': seed, 'samples': samples,
            'undefined_draw_redraw_count': redraws[0],
            'percentile_95_ci': [float(ci[0]), float(ci[1])],
        },
        'raw_rank_metrics_logistic_mapped': False,
        'test_accessed': False,
    }
    output = ROOT / 'artifacts/phase7_cross_database' / dataset \
        / 'paired_val_bootstrap.json'
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report, (target, b1_prediction, a1_prediction)


def summary_markdown(summary):
    lines = [
        '# Phase 7 Cross-Database Validation Summary', '',
        'All entries are train/validation-only. No test annotations or inference were used.',
        '',
        '| Dataset | B1 val SROCC | A1 val SROCC | A1-B1 | Paired 95% CI |',
        '|---|---:|---:|---:|---|',
    ]
    for row in summary['new_database_results']:
        ci = row['paired_bootstrap_95_ci']
        lines.append(
            f"| {row['dataset']} | {row['b1_best_val_raw_srocc']:.6f} | "
            f"{row['a1_best_val_raw_srocc']:.6f} | {row['a1_minus_b1']:+.6f} | "
            f"[{ci[0]:+.6f}, {ci[1]:+.6f}] |")
    row = summary['frozen_shrq_regular_reference']
    lines.extend([
        f"| SHRQ-Regular (frozen) | {row['b1_best_val_raw_srocc']:.6f} | "
        f"{row['a1_best_val_raw_srocc']:.6f} | {row['a1_minus_b1']:+.6f} | not rerun |",
        '',
        f"Four-new-database positive count: {summary['four_database_statistics']['positive_count']}/4.",
        f"Equal-weight mean difference: {summary['four_database_statistics']['equal_weight_mean']:+.6f}.",
        f"Equal-weight median difference: {summary['four_database_statistics']['equal_weight_median']:+.6f}.",
        f"Stratified bootstrap 95% CI: {summary['four_database_statistics']['stratified_bootstrap']['percentile_95_ci']}.",
        '',
        f"Preregistered conclusion: {summary['preregistered_conclusion']}.",
    ])
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20)
    args = parser.parse_args(argv)
    paired, arrays, rows, differences = {}, {}, [], []
    for dataset in DATASETS:
        pair, values = paired_report(dataset, args.samples, args.seed)
        paired[dataset], arrays[dataset] = pair, values
        b1 = read_json(ROOT / 'artifacts/phase7_cross_database'
                       / dataset / 'b1_result.json')
        a1 = read_json(ROOT / 'artifacts/phase7_cross_database'
                       / dataset / 'a1_result.json')
        if b1['data_order_manifest_sha256'] != a1['data_order_manifest_sha256']:
            raise ValueError(f'{dataset}: B1/A1 manifest mismatch')
        if (b1['initial_trainable_parameter_sha256']
                != a1['initial_trainable_parameter_sha256']):
            raise ValueError(f'{dataset}: initial trainable parameters differ')
        difference = pair['a1_minus_b1_raw_srocc']
        differences.append(difference)
        rows.append({
            'dataset': dataset,
            'b1_best_val_raw_srocc': b1['best_val_raw_srocc'],
            'a1_best_val_raw_srocc': a1['best_val_raw_srocc'],
            'a1_minus_b1': difference,
            'paired_bootstrap_95_ci': pair['bootstrap']['percentile_95_ci'],
            'data_order_manifest_sha256': b1['data_order_manifest_sha256'],
            'initial_trainable_parameter_sha256':
                b1['initial_trainable_parameter_sha256'],
        })

    rng = np.random.default_rng(args.seed)
    redraw_counts = {dataset: 0 for dataset in DATASETS}
    stratified_draws = []
    for _ in range(args.samples):
        database_draws = []
        for dataset in DATASETS:
            target, b1_prediction, a1_prediction = arrays[dataset]
            counter = [0]
            database_draws.append(draw_difference(
                target, b1_prediction, a1_prediction, rng, counter))
            redraw_counts[dataset] += counter[0]
        stratified_draws.append(float(np.mean(database_draws)))
    stratified_ci = np.percentile(stratified_draws, [2.5, 97.5])
    differences_array = np.asarray(differences)
    positive_count = int((differences_array > 0).sum())
    median = float(np.median(differences_array))
    mean = float(np.mean(differences_array))
    established = bool(
        positive_count >= 3 and median >= .01 and stratified_ci[0] > 0)
    five = np.append(differences_array, FROZEN_SHRQ['a1_minus_b1'])
    output_root = ROOT / 'outputs/phase7_cross_database'
    artifact_root = ROOT / 'artifacts/phase7_cross_database'
    test_named_files = sorted(
        str(path) for base in (output_root, artifact_root)
        if base.exists() for path in base.rglob('*')
        if path.is_file() and 'test' in path.name.lower())
    summary = {
        'phase': 'phase7_cross_database',
        'new_database_results': rows,
        'four_database_statistics': {
            'positive_count': positive_count, 'database_count': 4,
            'equal_weight_mean': mean, 'equal_weight_median': median,
            'stratified_bootstrap': {
                'seed': args.seed, 'samples': args.samples,
                'undefined_draw_redraw_count_by_database': redraw_counts,
                'percentile_95_ci': [
                    float(stratified_ci[0]), float(stratified_ci[1])],
            },
        },
        'frozen_shrq_regular_reference': FROZEN_SHRQ,
        'five_database_descriptive_statistics': {
            'positive_count': int((five > 0).sum()), 'database_count': 5,
            'equal_weight_mean': float(five.mean()),
            'equal_weight_median': float(np.median(five)),
        },
        'preregistered_gates': {
            'at_least_three_positive': positive_count >= 3,
            'median_at_least_0.01': median >= .01,
            'stratified_ci_lower_above_zero': float(stratified_ci[0]) > 0,
        },
        'preregistered_conclusion': (
            'cross_database_effect_established' if established
            else 'cross_database_effect_not_established'),
        'test_accessed': False, 'test_paths_inspected': False,
        'test_named_files': test_named_files,
    }
    if test_named_files:
        raise ValueError(f'test-named Phase 7 files found: {test_named_files}')
    (artifact_root / 'cross_database_summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    (artifact_root / 'SUMMARY.md').write_text(
        summary_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
