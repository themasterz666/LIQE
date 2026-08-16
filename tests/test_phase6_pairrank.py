import inspect
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import train_pairrank_a1 as trainer
from content_grouped_sampler import ContentGroupedBatchSampler, manifest_sha256
from pairrank_loss import ContentPairRankingLoss


def grouped_frame():
    rows = []
    for content in ('c0', 'c1', 'c2'):
        for algorithm in range(8):
            rows.append({
                'image_path': f'{content}/a{algorithm}.png',
                'mos': float(algorithm),
                'content_id': content,
                'algorithm_id': f'a{algorithm}',
                'dataset': 'synthetic',
            })
    return pd.DataFrame(rows)


def test_grouped_sampler_batches_are_pure_unique_and_complete():
    frame = grouped_frame()
    sampler = ContentGroupedBatchSampler(frame, seed=20)
    batches = sampler.batches_for_epoch(0)
    assert len(batches) == frame['content_id'].nunique()
    assert sum(map(len, batches)) == len(frame)
    assert sorted(index for batch in batches for index in batch) == list(range(len(frame)))
    for indices in batches:
        batch = frame.iloc[indices]
        assert batch['content_id'].nunique() == 1
        assert batch['algorithm_id'].nunique() == 8
        assert batch['image_path'].nunique() == 8


def test_grouped_sampler_manifest_is_stage_independent_and_deterministic():
    frame = grouped_frame()
    p0 = ContentGroupedBatchSampler(frame, seed=20).build_manifest(frame, 12)
    c3 = ContentGroupedBatchSampler(frame, seed=20).build_manifest(frame, 12)
    assert p0 == c3
    assert manifest_sha256(p0) == manifest_sha256(c3)
    assert p0['steps_per_epoch'] == 3
    assert p0['image_presentations_per_epoch'] == 24
    assert p0['epoch_manifests'][0] != p0['epoch_manifests'][1]


def test_grouped_sampler_rejects_duplicate_algorithm_or_image():
    frame = grouped_frame()
    frame.loc[1, 'algorithm_id'] = frame.loc[0, 'algorithm_id']
    with pytest.raises(ValueError, match='duplicate algorithm'):
        ContentGroupedBatchSampler(frame, seed=20)


def test_pairrank_uses_only_upper_triangle_same_content_and_gap():
    prediction = torch.tensor([.1, .7, .8, .2], requires_grad=True)
    mos = torch.tensor([.1, .7, .72, .9])
    loss, details = ContentPairRankingLoss(.10, .05)(
        prediction, mos, ['a', 'a', 'a', 'b'])
    assert torch.isfinite(loss)
    assert details['valid_pair_count'] == 2
    assert details['pair_indices'].tolist() == [[0, 1], [0, 2]]
    assert all(left < right for left, right in details['pair_indices'].tolist())


def test_correct_ranking_lowers_loss_and_quality_gets_finite_gradient():
    criterion = ContentPairRankingLoss(.10, .05)
    mos = torch.tensor([0.0, .3, .6, 1.0])
    wrong = torch.tensor([1.0, .6, .3, 0.0], requires_grad=True)
    correct = torch.tensor([0.0, .3, .6, 1.0], requires_grad=True)
    wrong_loss, _ = criterion(wrong, mos, ['a'] * 4)
    correct_loss, _ = criterion(correct, mos, ['a'] * 4)
    assert correct_loss < wrong_loss
    correct_loss.backward()
    assert correct.grad is not None
    assert torch.isfinite(correct.grad).all()
    assert correct.grad.abs().sum() > 0


def test_no_valid_pairs_returns_device_dtype_scalar_zero():
    prediction = torch.tensor([.2, .3], dtype=torch.float64, requires_grad=True)
    loss, details = ContentPairRankingLoss(.10, .05)(
        prediction, torch.tensor([.1, .1]), ['a', 'a'])
    assert loss.shape == ()
    assert loss.dtype == prediction.dtype
    assert loss.item() == 0
    assert details['valid_pair_count'] == 0
    loss.backward()
    assert torch.equal(prediction.grad, torch.zeros_like(prediction))


class ForwardSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.calls = []

    def forward(self, x, coords=None):
        self.calls.append((x, coords))
        quality = torch.sigmoid(x.mean(dim=(1, 2, 3, 4)) * self.weight)
        return {'quality': quality}


def test_metadata_stays_outside_model_forward_and_rank_has_gradient():
    model = ForwardSpy()
    optimizer = AdamW(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    batch = {
        'I': torch.rand(8, 5, 3, 4, 4),
        'coords': torch.rand(8, 5, 2),
        'mos': torch.linspace(0, 1, 8),
        'content_id': ['one'] * 8,
        'algorithm_id': [f'a{i}' for i in range(8)],
        'image_path': [f'i{i}' for i in range(8)],
    }
    before = model.weight.detach().clone()
    metrics = trainer.train_epoch(
        model, [batch], optimizer, scaler, torch.device('cpu'),
        ContentPairRankingLoss(), 0.01)
    assert len(model.calls) == 1
    assert len(model.calls[0]) == 2
    assert metrics['valid_pair_count'] == 28
    assert torch.isfinite(model.weight)
    assert not torch.equal(before, model.weight.detach())
    assert list(inspect.signature(model.forward).parameters) == ['x', 'coords']


def required_cli(tmp_path):
    return [
        '--stage', 'p0_grouped_huber', '--train-csv', 'train.csv',
        '--val-csv', 'val.csv', '--test-csv', str(tmp_path / 'absent_test.csv'),
        '--image-root', 'images', '--dataset', 'synthetic',
        '--liqe-ckpt', 'weights.pt', '--device', 'cpu', '--no-amp',
    ]


def test_train_cli_ignores_nonexistent_test_path(tmp_path, monkeypatch):
    called = {}

    def fake_run(args, device):
        called['test_csv'] = args.test_csv
        called['device'] = str(device)
        return {'test_accessed': False}

    monkeypatch.setattr(trainer, 'run_training', fake_run)
    trainer.main(required_cli(tmp_path))
    assert called == {
        'test_csv': str(tmp_path / 'absent_test.csv'), 'device': 'cpu'}


def test_resume_restores_sampler_optimizer_scheduler_epoch_and_best(tmp_path):
    model = ForwardSpy()
    optimizer = AdamW(model.parameters(), lr=.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=12)
    model(torch.ones(2, 2, 3, 2, 2), torch.zeros(2, 2, 2))[
        'quality'].sum().backward()
    optimizer.step()
    scheduler.step()
    args = SimpleNamespace(stage='c3_pairrank_a1')
    path = tmp_path / 'resume.pt'
    torch.save(trainer.checkpoint_payload(
        model, optimizer, scheduler, 4, .81, args), path)

    restored_model = ForwardSpy()
    restored_optimizer = AdamW(restored_model.parameters(), lr=.5)
    restored_scheduler = CosineAnnealingLR(restored_optimizer, T_max=3)
    state = trainer.restore_training_state(
        path, restored_model, restored_optimizer, restored_scheduler, 'cpu')
    assert state == {
        'start_epoch': 5, 'sampler_epoch': 5,
        'best_val_raw_srocc': .81}
    assert restored_optimizer.state_dict()['state']
    assert (restored_scheduler.state_dict()['last_epoch']
            == scheduler.state_dict()['last_epoch'])
    assert torch.equal(model.weight, restored_model.weight)


def test_strict_deterministic_flags_are_enabled():
    trainer.set_seed(20)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
