#!/usr/bin/env python
"""Finalize Phase 6 from train/validation artifacts only."""

import argparse
import json
from pathlib import Path


A1_FROZEN_SROCC = 0.8695014662756597


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--p0-result', required=True)
    parser.add_argument('--c3-result', required=True)
    parser.add_argument('--bootstrap', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--selection-output-root', required=True)
    args = parser.parse_args(argv)

    p0 = read_json(args.p0_result)
    c3 = read_json(args.c3_result)
    bootstrap = read_json(args.bootstrap)
    root = Path(args.selection_output_root)
    test_named_files = sorted(
        str(path) for path in root.rglob('*')
        if path.is_file() and 'test' in path.name.lower()) if root.exists() else []
    p0_score = float(p0['best_val_raw_srocc'])
    c3_score = float(c3['best_val_raw_srocc'])
    ci = bootstrap['bootstrap']['percentile_95_ci']
    manifest_equal = (
        p0['sampler_manifest_sha256'] == c3['sampler_manifest_sha256'])
    p0_grouped_harmful = p0_score < A1_FROZEN_SROCC - 0.005
    c3_gate = (
        not p0_grouped_harmful
        and c3_score - p0_score >= 0.01
        and c3_score - A1_FROZEN_SROCC >= 0.01
        and float(ci[0]) > 0.0)
    report = {
        'phase': 'phase6_pairrank',
        'frozen_a1_grid2_val_raw_srocc': A1_FROZEN_SROCC,
        'p0_best_val_raw_srocc': p0_score,
        'c3_best_val_raw_srocc': c3_score,
        'differences': {
            'p0_minus_a1': p0_score - A1_FROZEN_SROCC,
            'c3_minus_p0': c3_score - p0_score,
            'c3_minus_a1': c3_score - A1_FROZEN_SROCC,
        },
        'paired_bootstrap_c3_minus_p0_95_ci': ci,
        'sampler_manifest_hashes': {
            'p0': p0['sampler_manifest_sha256'],
            'c3': c3['sampler_manifest_sha256'],
            'identical': manifest_equal,
        },
        'model_forward_signature': 'forward(x, coords=None)',
        'model_forward_arguments_used': ['I', 'coords'],
        'metadata_forwarded_to_model': False,
        'train_steps_per_epoch': [row['train']['steps'] for row in p0['history']],
        'train_image_presentations_per_epoch': [
            row['train']['image_presentations'] for row in p0['history']],
        'p0_valid_pair_counts': [
            row['train']['valid_pair_count'] for row in p0['history']],
        'c3_valid_pair_counts': [
            row['train']['valid_pair_count'] for row in c3['history']],
        'selection_paths': {
            'p0_result': str(Path(args.p0_result).resolve()),
            'c3_result': str(Path(args.c3_result).resolve()),
            'paired_bootstrap': str(Path(args.bootstrap).resolve()),
        },
        'selection_split': 'val',
        'test_accessed': False,
        'test_csv_opened': False,
        'test_named_files': test_named_files,
        'gates': {
            'p0_grouped_sampler_harmful': p0_grouped_harmful,
            'c3_proceed': c3_gate,
            'decision': 'proceed_to_c4_design' if c3_gate else 'stop_c3',
        },
    }
    if not manifest_equal:
        raise ValueError('P0/C3 sampler manifest hashes differ')
    if test_named_files:
        raise ValueError(f'test-named files found in Phase 6 outputs: {test_named_files}')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
