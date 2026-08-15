#!/usr/bin/env python
"""Write one train/val-only result report for a matched grid-3 run."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--command', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    history = json.loads((run_dir / 'history.json').read_text())
    config = json.loads((run_dir / 'config.json').read_text())
    valid = [item for item in history if item['val_raw_srocc'] is not None]
    best = max(valid, key=lambda item: item['val_raw_srocc'])
    best_path = run_dir / 'best.pt'
    environment_path = run_dir / 'environment.json'
    report = {
        'test_accessed': False,
        'test_csv_opened': False,
        'test_inference_run': False,
        'command': args.command,
        'git_commit': subprocess.run(
            ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True,
            text=True).stdout.strip(),
        'run_dir': str(run_dir),
        'config': config,
        'environment': json.loads(environment_path.read_text()),
        'all_epochs': history,
        'best_epoch': best['epoch'],
        'best_val_raw_srocc': best['val_raw_srocc'],
        'best_checkpoint': str(best_path),
        'best_checkpoint_sha256': sha256(best_path),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
