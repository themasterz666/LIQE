import sys

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ImageDataset_DQA import build_calibration_manifest, set_calibration_dataset
from evaluate_c0b_calibration import load_calibrator_checkpoint
from local_artifact_calibrator import PromptInitializedCosineCalibrator
from train_c0b import _evaluate, parse_args
from train_lac_src import args_parser as lac_args_parser


def _make_calibration_data(tmp_path):
    image_root = tmp_path / 'images'
    image_root.mkdir()
    rows = []
    for index in range(5):
        pixels = np.full((240, 260, 3), 20 + index * 30, dtype=np.uint8)
        image_name = f'{index}.png'
        Image.fromarray(pixels).save(image_root / image_name)
        rows.append({
            'image_path': image_name, 'mos': 20 + index,
            'content_id': f'content-{index}', 'algorithm_id': 'm',
            'dataset': 'temporary',
        })
    csv_path = tmp_path / 'train.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, image_root


def test_fixed_holdout_generation_and_manifest_are_repeatable(tmp_path):
    csv_path, image_root = _make_calibration_data(tmp_path)
    first_manifest = build_calibration_manifest(csv_path, seed=20)
    second_manifest = build_calibration_manifest(csv_path, seed=20)
    assert first_manifest['manifest_payload_sha256'] == second_manifest['manifest_payload_sha256']
    assert first_manifest['fixed_holdout']['records_sha256'] == second_manifest['fixed_holdout']['records_sha256']
    kwargs = dict(
        csv_file=csv_path, img_dir=image_root, mos_min=20, mos_max=24,
        content_ids=first_manifest['holdout']['content_ids'], grid_size=2,
        train=False, deterministic=True, instances_per_sample=4,
        fixed_holdout_records=first_manifest['fixed_holdout']['records'],
        num_workers=0, batch_size=1, seed=20)
    first = set_calibration_dataset(**kwargs).dataset[0]
    torch.manual_seed(999)
    second = set_calibration_dataset(**kwargs).dataset[0]
    assert torch.equal(first['local_views'], second['local_views'])
    assert torch.equal(first['artifact_label'], second['artifact_label'])
    assert first['content_id'] == second['content_id']


def test_c0b_evaluation_uses_local_path_not_quality_forward():
    class LocalOnlyBackbone:
        def eval(self):
            return self

        def forward(self, *_args, **_kwargs):
            raise AssertionError('A1 quality forward must not be called')

        def local_artifact_outputs(self, views):
            feature = torch.ones(views.size(0), views.size(1), 7)
            raw = torch.zeros(views.size(0), views.size(1), 7)
            return feature, raw, raw, raw.softmax(-1)

    calibrator = PromptInitializedCosineCalibrator(torch.eye(7))
    batch = {
        'local_views': torch.ones(1, 4, 3, 224, 224),
        'artifact_label': torch.tensor([[0, 1, 2, 3]]),
    }
    report = _evaluate(LocalOnlyBackbone(), calibrator, [batch], torch.device('cpu'))
    assert report['top1_total'] == 4


def test_c0b_and_lac_cli_have_no_test_csv_path(monkeypatch):
    with pytest.raises(SystemExit):
        parse_args([
            '--train-csv', 'train.csv', '--image-root', 'images',
            '--liqe-ckpt', 'weights.pt', '--test-csv', 'does-not-exist.csv'])
    for stage in ('c1', 'c2'):
        monkeypatch.setattr(sys, 'argv', [
            'train_lac_src.py', '--stage', stage, '--train-csv', 'train.csv',
            '--val-csv', 'val.csv', '--image-root', 'images', '--dataset', 'x',
            '--liqe-ckpt', 'weights.pt', '--c0b-checkpoint', 'c0b.pt',
            '--c0b-audit', 'c0b.json', '--c0b-manifest', 'manifest.json',
            '--normalization', 'normalization.json'])
        args = lac_args_parser()
        assert args.test_after_selection == 'false'
        assert args.test_csv is None


def test_explicit_checkpoint_loader_changes_calibrator_state(tmp_path):
    text = torch.eye(7)
    first = PromptInitializedCosineCalibrator(text)
    second = PromptInitializedCosineCalibrator(text)
    with torch.no_grad():
        second.bias[6] = 20
    first_path, second_path = tmp_path / 'first.pt', tmp_path / 'second.pt'
    torch.save({'epoch': 1, 'model_state_dict': first.state_dict()}, first_path)
    torch.save({'epoch': 2, 'model_state_dict': second.state_dict()}, second_path)
    target = PromptInitializedCosineCalibrator(text)
    load_calibrator_checkpoint(target, first_path)
    first_logits = target(torch.eye(7)[:1].unsqueeze(0)).detach().clone()
    checkpoint, audit = load_calibrator_checkpoint(target, second_path)
    second_logits = target(torch.eye(7)[:1].unsqueeze(0)).detach().clone()
    assert checkpoint['epoch'] == 2 and audit['exact_key_match']
    assert not torch.equal(first_logits, second_logits)
