import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import train_cross_database as trainer
from epoch_order_sampler import EpochShuffleBatchSampler, manifest_sha256
from scripts.phase7_pre_audit import SPLITS


def cli_args(stage='b1'):
    return [
        '--stage', stage, '--train-csv', 'train.csv',
        '--val-csv', 'val.csv', '--image-root', 'images',
        '--dataset', 'synthetic', '--manifest-reference', 'manifest.json',
        '--liqe-ckpt', 'weights/LIQE.pt', '--device', 'cpu', '--no-amp',
    ]


def test_four_database_configuration_contains_only_train_and_val_paths():
    assert set(SPLITS) == {'DHQ', 'SHRQ-Aerial', 'exBeDDE', 'IVCDehazing'}
    for paths in SPLITS.values():
        assert set(paths) == {'train', 'val', 'image_root'}
        assert paths['train'].endswith('_train.csv')
        assert paths['val'].endswith('_val.csv')


def test_train_cli_initializes_without_any_test_argument():
    for stage in ('b1', 'a1'):
        args = trainer.parse_args(cli_args(stage))
        assert args.stage == stage
        assert not hasattr(args, 'test_csv')
        assert args.test_after_selection == 'false'


def test_normalization_uses_train_only_and_is_stage_independent(tmp_path):
    train = tmp_path / 'train.csv'
    pd.DataFrame({'mos': [2.0, 4.0, 10.0]}).to_csv(train, index=False)
    frame = pd.read_csv(train)
    b1 = trainer.train_normalization(frame, train)
    a1 = trainer.train_normalization(frame, train)
    assert b1 == a1
    assert b1['mos_min'] == 2.0 and b1['mos_max'] == 10.0
    assert b1['source'] == str(train.resolve())


def test_b1_a1_epoch_manifests_are_identical_for_same_seed():
    frame = pd.DataFrame({'image_path': [f'i{i}' for i in range(19)]})
    b1 = EpochShuffleBatchSampler(19, 8, 20).build_manifest(frame, 12)
    a1 = EpochShuffleBatchSampler(19, 8, 20).build_manifest(frame, 12)
    assert b1 == a1
    assert manifest_sha256(b1) == manifest_sha256(a1)
    assert b1['steps_per_epoch'] == 3
    assert b1['image_presentations_per_epoch'] == 19
    for epoch in b1['epoch_manifests']:
        assert sorted(index for batch in epoch['batches']
                      for index in batch['indices']) == list(range(19))


def test_phase7_command_uses_official_checkpoint_and_has_no_test_csv():
    command = Path('commands/train_phase7_cross_database.sh').read_text()
    assert command.count('--liqe-ckpt weights/LIQE.pt') == 2
    assert '--test-csv' not in command
    assert 'test.csv' not in command
    assert 'seed 21' not in command and 'grid-size 3' not in command


class ForwardSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.1))
        self.calls = []

    def forward(self, x, coords=None):
        self.calls.append((x, coords))
        return {'quality': torch.sigmoid(
            x.mean(dim=(1, 2, 3, 4)) * self.weight)}


def test_model_forward_receives_only_images_and_coords():
    model = ForwardSpy()
    optimizer = AdamW(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    batch = {
        'I': torch.rand(3, 5, 3, 4, 4),
        'coords': torch.rand(3, 5, 2),
        'mos': torch.rand(3),
        'content_id': ['metadata'] * 3,
        'algorithm_id': ['a', 'b', 'c'],
        'dataset': ['synthetic'] * 3,
    }
    result = trainer.train_epoch(
        model, [batch], optimizer, scaler, torch.device('cpu'))
    assert result['steps'] == 1 and result['image_presentations'] == 3
    assert len(model.calls) == 1 and len(model.calls[0]) == 2


def test_best_checkpoint_selection_is_val_raw_srocc_only():
    history = [
        {'epoch': 0, 'val_raw_srocc': .4, 'val_raw_plcc_descriptive': .9},
        {'epoch': 1, 'val_raw_srocc': .8, 'val_raw_plcc_descriptive': .1},
    ]
    assert trainer.best_history_record(history)['epoch'] == 1


def test_resume_restores_epoch_optimizer_scheduler_rng_data_order_and_best(tmp_path):
    trainer.set_seed(20)
    model = ForwardSpy()
    optimizer = AdamW(model.parameters(), lr=.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=12)
    model(torch.ones(2, 2, 3, 2, 2), torch.zeros(2, 2, 2))[
        'quality'].sum().backward()
    optimizer.step()
    scheduler.step()
    args = SimpleNamespace(stage='b1')
    path = tmp_path / 'resume.pt'
    torch.save(trainer.checkpoint_payload(
        model, optimizer, scheduler, 5, .72, args), path)

    restored_model = ForwardSpy()
    restored_optimizer = AdamW(restored_model.parameters(), lr=.5)
    restored_scheduler = CosineAnnealingLR(restored_optimizer, T_max=3)
    state = trainer.restore_training_state(
        path, restored_model, restored_optimizer, restored_scheduler, 'cpu')
    assert state == {
        'start_epoch': 6, 'data_order_epoch': 6,
        'best_val_raw_srocc': .72}
    assert restored_optimizer.state_dict()['state']
    assert restored_scheduler.state_dict()['last_epoch'] == 1
    assert torch.equal(model.weight, restored_model.weight)


def test_manifest_reference_rejects_any_order_difference(tmp_path):
    frame = pd.DataFrame({'image_path': [f'i{i}' for i in range(10)]})
    expected = EpochShuffleBatchSampler(10, 8, 20).build_manifest(frame, 12)
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({
        'manifest': expected, 'manifest_sha256': manifest_sha256(expected)}))
    assert trainer.load_manifest_reference(path, expected) == manifest_sha256(expected)
    different = EpochShuffleBatchSampler(10, 8, 21).build_manifest(frame, 12)
    with pytest.raises(ValueError, match='manifest mismatch'):
        trainer.load_manifest_reference(path, different)


def test_strict_deterministic_flags():
    trainer.set_seed(20)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
