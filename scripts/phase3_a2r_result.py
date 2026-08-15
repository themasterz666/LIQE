#!/usr/bin/env python
"""Create a val-only A2R selection report; never opens test data."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
A1_HISTORY = ROOT / (
    'outputs/formal_selection/a1/formal_seed20/seed_20/SHRQ-Regular/'
    'history.json')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def best(history):
    finite = [item for item in history if item['val_raw_srocc'] is not None]
    return max(finite, key=lambda item: item['val_raw_srocc'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--command', required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    history = json.loads((run_dir / 'history.json').read_text())
    config = json.loads((run_dir / 'config.json').read_text())
    a1_history = json.loads(A1_HISTORY.read_text())
    a1_best = best(a1_history)
    a2r_best = best(history)
    best_path = run_dir / 'best.pt'
    if not best_path.is_file():
        raise FileNotFoundError(f'No A2R best checkpoint at {best_path}')

    threshold = a1_best['val_raw_srocc'] - 0.01
    delta = a2r_best['val_raw_srocc'] - a1_best['val_raw_srocc']
    if a2r_best['val_raw_srocc'] < threshold:
        decision = 'stop_spatial_first_version'
        next_action = (
            'Do not run grid 3 or Full. Retain A1 as the CLIP-prompt '
            'baseline and redesign the local module.')
    elif delta >= 0.01:
        decision = 'eligible_to_discuss_training_heterogeneity'
        next_action = (
            'A2R exceeds A1 by at least 0.01 on val. Only now may the '
            'project discuss training heterogeneity or teacher relation loss.')
    else:
        decision = 'run_one_grid3_a2r_val_only'
        next_action = (
            'Run exactly one grid_size=3 A2R val-only experiment with all '
            'other settings unchanged; do not run Full or test.')

    report = {
        'test_csv_opened': False,
        'test_inference_run': False,
        'command': args.command,
        'git_commit': subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip(),
        'run_dir': str(run_dir),
        'config': config,
        'all_epochs': history,
        'a1_best_val_raw_srocc': a1_best['val_raw_srocc'],
        'a1_best_epoch': a1_best['epoch'],
        'best_epoch': a2r_best['epoch'],
        'best_val_raw_srocc': a2r_best['val_raw_srocc'],
        'best_checkpoint': str(best_path),
        'best_checkpoint_sha256': sha256(best_path),
        'difference_from_a1': delta,
        'selection_rule': {
            'a1_minus_0_01': threshold,
            'a1_plus_0_01': a1_best['val_raw_srocc'] + 0.01,
        },
        'decision': decision,
        'next_action': next_action,
    }
    output = ROOT / 'artifacts/phase3_a2r/result.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
