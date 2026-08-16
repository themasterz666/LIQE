#!/usr/bin/env python
"""Read-only train-split audit for content-grouped PairRank feasibility.

This script intentionally hard-codes only the five permitted *train* CSVs.
It never accepts, glob-searches, or opens validation/test annotations.
"""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / 'artifacts/phase6_content_pair_audit'
DATASETS = {
    'DHQ': Path('/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv'),
    'SHRQ-Regular': Path('/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv'),
    'SHRQ-Aerial': Path('/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv'),
    'exBeDDE': Path('/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv'),
    'IVCDehazing': Path('/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv'),
}
REQUIRED_COLUMNS = ('image_path', 'mos', 'content_id', 'algorithm_id')
THRESHOLDS = (0.02, 0.05, 0.10)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values):
    if not values:
        return {'count': 0, 'min': None, 'p25': None, 'median': None,
                'mean': None, 'p75': None, 'p90': None, 'p95': None,
                'max': None}
    values = np.asarray(values, dtype=float)
    return {
        'count': int(values.size), 'min': float(values.min()),
        'p25': float(np.quantile(values, .25)),
        'median': float(np.quantile(values, .50)), 'mean': float(values.mean()),
        'p75': float(np.quantile(values, .75)), 'p90': float(np.quantile(values, .90)),
        'p95': float(np.quantile(values, .95)), 'max': float(values.max()),
    }


def distribution(values):
    summary = quantiles(values)
    summary['histogram'] = {
        str(key): int(value) for key, value in sorted(Counter(values).items())}
    return summary


def build_content_pairs(frame, threshold):
    """Construct only intra-content, non-tie pairs with signed MOS labels."""
    pairs = defaultdict(list)
    for content_id, group in frame.groupby('content_id', sort=True):
        rows = list(group.index)
        for left, right in combinations(rows, 2):
            difference = float(frame.at[left, 'normalized_mos'] -
                               frame.at[right, 'normalized_mos'])
            if abs(difference) < threshold:
                continue
            pairs[str(content_id)].append({
                'content_id': str(content_id), 'left_index': int(left),
                'right_index': int(right), 'label': int(np.sign(difference)),
                'abs_normalized_mos_difference': abs(difference),
                'left_algorithm_id': str(frame.at[left, 'algorithm_id']),
                'right_algorithm_id': str(frame.at[right, 'algorithm_id']),
            })
    return pairs


class ContentPairSampler:
    """Fixed-seed dry-run sampler: at most eight valid pairs per content."""

    def __init__(self, pairs_by_content, seed=20, max_pairs_per_content=8):
        self.pairs_by_content = pairs_by_content
        self.seed = int(seed)
        self.max_pairs_per_content = int(max_pairs_per_content)

    def sample_epoch(self):
        rng = np.random.default_rng(self.seed)
        selected = []
        for content_id in sorted(self.pairs_by_content):
            candidates = self.pairs_by_content[content_id]
            take = min(self.max_pairs_per_content, len(candidates))
            if take:
                indices = rng.permutation(len(candidates))[:take]
                selected.extend(candidates[int(index)] for index in indices)
        return selected


def sampler_report(pairs_by_content, total_contents, seed=20):
    sampled = ContentPairSampler(pairs_by_content, seed=seed).sample_epoch()
    contents = {pair['content_id'] for pair in sampled}
    algorithms = Counter(
        '|'.join(sorted((pair['left_algorithm_id'], pair['right_algorithm_id'])))
        for pair in sampled)
    return {
        'seed': int(seed), 'max_pairs_per_content': 8,
        'actual_pair_count': len(sampled),
        'content_count': len(contents),
        'content_coverage': (float(len(contents) / total_contents)
                             if total_contents else 0.0),
        'algorithm_combination_distribution': {
            key: int(value) for key, value in sorted(algorithms.items())},
        'pair_labels': {
            '-1': sum(pair['label'] == -1 for pair in sampled),
            '1': sum(pair['label'] == 1 for pair in sampled),
        },
    }


def analyze_frame(frame, dataset_name, csv_path=None, csv_sha256=None, seed=20):
    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    report = {
        'dataset': dataset_name, 'csv_path': str(Path(csv_path).resolve()) if csv_path else None,
        'csv_sha256': csv_sha256, 'test_accessed': False, 'val_accessed': False,
        'required_columns': list(REQUIRED_COLUMNS),
    }
    if missing:
        report.update({'status': 'missing_required_columns',
                       'columns': [str(column) for column in frame.columns],
                       'missing_required_columns': missing})
        return report
    frame = frame.copy()
    report['status'] = 'ok'
    report['rows'] = int(len(frame))
    report['columns'] = [str(column) for column in frame.columns]
    frame['mos'] = pd.to_numeric(frame['mos'], errors='raise')
    report['train_mos'] = {'min': float(frame['mos'].min()),
                           'max': float(frame['mos'].max())}
    raw_range = report['train_mos']['max'] - report['train_mos']['min']
    if raw_range <= 0:
        raise ValueError(f'{dataset_name}: train MOS range must be positive')
    frame['normalized_mos'] = (
        (frame['mos'] - report['train_mos']['min']) / raw_range)
    missing_algorithms = frame['algorithm_id'].isna() | (
        frame['algorithm_id'].astype(str).str.strip() == '')
    missing_contents = frame['content_id'].isna() | (
        frame['content_id'].astype(str).str.strip() == '')
    if missing_contents.any():
        raise ValueError(f'{dataset_name}: missing content_id rows')
    frame['content_id'] = frame['content_id'].astype(str)
    frame['algorithm_id'] = frame['algorithm_id'].astype(str)
    report['unique_content_id_count'] = int(frame['content_id'].nunique())
    report['unique_algorithm_id_count'] = int(frame['algorithm_id'].nunique())
    report['duplicate_image_path_count'] = int(frame['image_path'].duplicated().sum())
    report['missing_algorithm_id_rows'] = int(missing_algorithms.sum())

    groups = list(frame.groupby('content_id', sort=True))
    sizes = [len(group) for _, group in groups]
    algorithms_per_content = [int(group['algorithm_id'].nunique())
                              for _, group in groups]
    report['samples_per_content'] = distribution(sizes)
    report['unique_algorithms_per_content'] = distribution(algorithms_per_content)
    report['sample_coverage_group_size_ge_2'] = float(
        sum(size for size in sizes if size >= 2) / len(frame)) if len(frame) else 0.0
    report['all_within_content_unordered_image_pair_count'] = int(
        sum(size * (size - 1) // 2 for size in sizes))

    spans_raw = [float(group['mos'].max() - group['mos'].min())
                 for _, group in groups]
    spans_normalized = [float(group['normalized_mos'].max() -
                              group['normalized_mos'].min())
                        for _, group in groups]
    report['content_mos_span'] = {
        'raw': quantiles(spans_raw),
        'normalized': quantiles(spans_normalized),
    }
    duplicate_algorithm_groups = []
    for content_id, group in groups:
        counts = group['algorithm_id'].value_counts()
        for algorithm_id, count in counts[counts > 1].items():
            duplicate_algorithm_groups.append({
                'content_id': str(content_id), 'algorithm_id': str(algorithm_id),
                'rows': int(count)})
    report['content_algorithm_audit'] = {
        'content_algorithm_pairs_with_duplicate_images': len(duplicate_algorithm_groups),
        'duplicate_algorithm_groups': duplicate_algorithm_groups,
        'missing_algorithm_id_rows': int(missing_algorithms.sum()),
    }

    threshold_report = {}
    pairs_at_005 = None
    for threshold in THRESHOLDS:
        pairs = build_content_pairs(frame, threshold)
        flat_pairs = [pair for value in pairs.values() for pair in value]
        covered = {index for pair in flat_pairs
                   for index in (pair['left_index'], pair['right_index'])}
        threshold_report[f'{threshold:.2f}'] = {
            'threshold': threshold,
            'valid_pair_count': len(flat_pairs),
            'pair_ratio_of_all_within_content_pairs': (
                float(len(flat_pairs) /
                      report['all_within_content_unordered_image_pair_count'])
                if report['all_within_content_unordered_image_pair_count'] else 0.0),
            'covered_sample_count': len(covered),
            'covered_sample_ratio': float(len(covered) / len(frame)) if len(frame) else 0.0,
            'abs_normalized_mos_difference_quantiles': quantiles([
                pair['abs_normalized_mos_difference'] for pair in flat_pairs]),
        }
        if threshold == .05:
            pairs_at_005 = pairs
    report['thresholds'] = threshold_report
    report['valid_pair_count_at_0.05'] = threshold_report['0.05']['valid_pair_count']
    report['valid_pair_coverage_sample_count_at_0.05'] = (
        threshold_report['0.05']['covered_sample_count'])
    report['valid_pair_coverage_sample_ratio_at_0.05'] = (
        threshold_report['0.05']['covered_sample_ratio'])
    report['sampler_dry_run_at_0.05'] = sampler_report(
        pairs_at_005, report['unique_content_id_count'], seed=seed)
    report['viability_inputs'] = {
        'sample_coverage_group_size_ge_2': report['sample_coverage_group_size_ge_2'],
        'valid_pair_count_at_0.05': report['valid_pair_count_at_0.05'],
        'median_normalized_content_mos_span': report['content_mos_span']['normalized']['median'],
        'sampler_content_coverage': report['sampler_dry_run_at_0.05']['content_coverage'],
    }
    inputs = report['viability_inputs']
    report['viable'] = bool(
        inputs['sample_coverage_group_size_ge_2'] >= .70 and
        inputs['valid_pair_count_at_0.05'] >= 300 and
        inputs['median_normalized_content_mos_span'] >= .05 and
        inputs['sampler_content_coverage'] >= .70)
    return report


def design_markdown(viable_datasets):
    names = ', '.join(viable_datasets)
    return f"""# PairRank design — prepared only, not implemented or trained

This note is conditional on the train-only audit: viable dataset(s): {names}.
It is a proposed validation-only study, not a demonstrated method or result.

## C3 PairRank-A1

Keep A1's single-image dehaze-prompt quality score unchanged.  During training,
retain the clean-image MOS Huber objective and add a logistic pairwise ranking
loss only for pairs drawn from the same `content_id`, after dropping normalized
MOS ties below the selected threshold.  `content_id`, `algorithm_id`, and pair
labels exist only in the training sampler/loss; they never enter model `forward`
or test-time inference.

## C4 PairRank-Statistic

Only if C3 first succeeds in a validation-only comparison, evaluate three
zero-initialized scalar residual coefficients over A1 local prompt quality/risk
statistics (mean, dispersion, coordinate-derived edge contrast).  No spatial
MLP, attention pooling, A2/A2R checkpoint, or test selection is allowed.
PairRank supplies training signal; a single image remains the sole inference
input.

## Controlled comparison and motivation

C3/C4 must start from the same official LIQE checkpoint, fixed split, seed and
data order, with `test=false`. LIQE motivates prompt-based quality prediction;
SHDIQA motivates checking localized heterogeneous degradation. Same-content
relative ranking can reduce scene-semantic confounding because paired images
share scene content while differing in dehazing algorithm/output. This is only
a rationale: the audit establishes pair availability, not DQA MOS improvement.
"""


def write_summary(reports):
    lines = [
        '# Phase 6 content-grouped PairRank feasibility audit', '',
        'Train CSVs only. No validation/test CSV was opened, no loader or model was built.', '',
        '| Dataset | Train rows | Contents | Group coverage | Valid pairs @0.05 | Median normalized MOS span | Sampler coverage | Viable |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for name, report in reports.items():
        if report['status'] != 'ok':
            lines.append(f'| {name} | error | — | — | — | — | — | no |')
            continue
        values = report['viability_inputs']
        lines.append(
            f"| {name} | {report['rows']} | {report['unique_content_id_count']} | "
            f"{values['sample_coverage_group_size_ge_2']:.3f} | "
            f"{values['valid_pair_count_at_0.05']} | "
            f"{values['median_normalized_content_mos_span']:.4f} | "
            f"{values['sampler_content_coverage']:.3f} | "
            f"{'yes' if report['viable'] else 'no'} |")
    shrq = reports.get('SHRQ-Regular', {})
    lines.extend(['', '## SHRQ-Regular decision', ''])
    if shrq.get('status') == 'ok' and shrq.get('viable'):
        lines.append('SHRQ-Regular meets the PairRank feasibility gate. This is not a model result.')
    elif shrq.get('status') == 'ok':
        failed = []
        inputs = shrq['viability_inputs']
        if inputs['sample_coverage_group_size_ge_2'] < .70:
            failed.append('group-size sample coverage < 0.70')
        if inputs['valid_pair_count_at_0.05'] < 300:
            failed.append('valid pairs @0.05 < 300')
        if inputs['median_normalized_content_mos_span'] < .05:
            failed.append('median normalized MOS span < 0.05')
        if inputs['sampler_content_coverage'] < .70:
            failed.append('sampler content coverage < 0.70')
        lines.append('SHRQ-Regular is not viable: ' + '; '.join(failed) + '.')
    else:
        lines.append('SHRQ-Regular could not be audited; see its JSON.')
    lines.append('')
    (ARTIFACT_DIR / 'SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name, csv_path in DATASETS.items():
        if not csv_path.is_file():
            report = {
                'dataset': name, 'status': 'train_csv_not_found',
                'csv_path': str(csv_path.resolve()),
                'test_accessed': False, 'val_accessed': False,
            }
        else:
            # This is the sole annotation read in the script: one fixed train CSV.
            frame = pd.read_csv(csv_path)
            report = analyze_frame(
                frame, name, csv_path=csv_path, csv_sha256=sha256(csv_path))
        reports[name] = report
        (ARTIFACT_DIR / f'{name}.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    write_summary(reports)
    viable = [name for name, report in reports.items() if report.get('viable')]
    if viable:
        (ARTIFACT_DIR / 'PAIRRANK_DESIGN.md').write_text(
            design_markdown(viable), encoding='utf-8')
    artifact_paths = [ARTIFACT_DIR / f'{name}.json' for name in DATASETS]
    artifact_paths.append(ARTIFACT_DIR / 'SUMMARY.md')
    if viable:
        artifact_paths.append(ARTIFACT_DIR / 'PAIRRANK_DESIGN.md')
    (ARTIFACT_DIR / 'SHA256SUMS.txt').write_text(
        ''.join(f'{sha256(path)}  {path.name}\n' for path in artifact_paths),
        encoding='utf-8')
    print(json.dumps({
        'datasets': {name: report.get('viable') for name, report in reports.items()},
        'test_accessed': False, 'val_accessed': False,
    }, indent=2))


if __name__ == '__main__':
    main()
