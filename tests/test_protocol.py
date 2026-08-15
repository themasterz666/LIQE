import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import HeteroLIQE as hetero_module
import dqa_metrics
import train_hetero_dqa as trainer
from HeteroLIQE import HeteroLIQE, MeanPromptDQA
from tests.test_shapes import FakeCLIP


class TinyDQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(1, 1)
        nn.init.constant_(self.model.weight, 1.0)
        nn.init.zeros_(self.model.bias)

    def forward(self, images, coords):
        del coords
        feature = images.mean(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)
        return {'quality': torch.sigmoid(self.model(feature)).squeeze(1)}


def write_split(root, name, values):
    rows = []
    image_dir = root / 'images'
    image_dir.mkdir(exist_ok=True)
    for index, (pixel, mos) in enumerate(values):
        image_name = f'{name}_{index}.png'
        Image.fromarray(
            np.full((224, 224, 3), pixel, dtype=np.uint8)
        ).save(image_dir / image_name)
        rows.append({
            'image_path': f'images/{image_name}',
            'mos': mos,
            'content_id': f'{name}-content-{index}',
            'algorithm_id': 'method',
            'dataset': 'temporary',
        })
    path = root / f'{name}.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_default_training_does_not_access_test_csv(tmp_path, monkeypatch):
    train_csv = write_split(tmp_path, 'train', [(20, 0.0), (220, 1.0)])
    val_csv = write_split(tmp_path, 'val', [(30, 0.0), (210, 1.0)])
    forbidden_test = tmp_path / 'must_not_be_read.csv'
    original_read_csv = trainer.pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if Path(path) == forbidden_test:
            raise AssertionError('default training accessed test CSV')
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(trainer.pd, 'read_csv', guarded_read_csv)
    monkeypatch.setattr(trainer, 'build_model', lambda *args: TinyDQA())
    monkeypatch.setattr(
        trainer, 'environment_record',
        lambda device: {'device': str(device), 'cuda_available': False})
    output_root = tmp_path / 'outputs'
    trainer.main([
        '--train-csv', str(train_csv),
        '--val-csv', str(val_csv),
        '--test-csv', str(forbidden_test),
        '--image-root', str(tmp_path),
        '--dataset', 'temporary',
        '--stage', 'b1',
        '--run-name', 'isolation',
        '--output-root', str(output_root),
        '--grid-size', '2',
        '--batch-size', '2',
        '--epochs', '1',
        '--num-workers', '0',
        '--device', 'cpu',
        '--no-amp',
    ])
    run = output_root / 'b1/isolation/seed_20/temporary'
    assert (run / 'best.pt').is_file()
    assert (run / 'last.pt').is_file()
    assert (run / 'val_predictions_best.csv').is_file()
    assert not (run / 'test_predictions.csv').exists()
    assert not (run / 'metrics.json').exists()


def test_resume_restores_epoch_optimizer_scheduler_and_best(tmp_path):
    args = SimpleNamespace(stage='b1')
    model = TinyDQA()
    optimizer = AdamW(model.parameters(), lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=5)
    loss = model(
        torch.ones(2, 2, 3, 2, 2), torch.zeros(2, 2, 2)
    )['quality'].sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    path = tmp_path / 'resume.pt'
    torch.save(
        trainer.checkpoint_payload(
            model, optimizer, scheduler, 3, 0.73, args), path)

    restored_model = TinyDQA()
    restored_optimizer = AdamW(restored_model.parameters(), lr=0.5)
    restored_scheduler = CosineAnnealingLR(restored_optimizer, T_max=9)
    result = trainer.restore_training_state(
        path, restored_model, restored_optimizer, restored_scheduler, 'cpu')
    assert result == {
        'start_epoch': 4, 'best_val_raw_srocc': 0.73}
    assert restored_optimizer.state_dict()['state']
    assert (
        restored_scheduler.state_dict()['last_epoch']
        == scheduler.state_dict()['last_epoch'])
    for expected, actual in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(expected, actual)


def test_native_fp16_clip_parameters_disable_grad_scaler(monkeypatch):
    model = TinyDQA().half()
    called = {}

    class DummyScaler:
        pass

    def fake_scaler(device_type, enabled):
        called['device_type'] = device_type
        called['enabled'] = enabled
        return DummyScaler()

    monkeypatch.setattr(trainer.torch.amp, 'GradScaler', fake_scaler)
    scaler, precision = trainer.configure_amp(
        model, torch.device('cuda'), requested_amp=True)
    assert isinstance(scaler, DummyScaler)
    assert precision == {
        'autocast_enabled': True,
        'grad_scaler_enabled': False,
        'native_fp16_trainable_parameters': True,
    }
    assert called == {'device_type': 'cuda', 'enabled': False}


def test_fp32_training_parameters_enable_grad_scaler(monkeypatch):
    called = {}

    def fake_scaler(device_type, enabled):
        called['device_type'] = device_type
        called['enabled'] = enabled
        return object()

    monkeypatch.setattr(trainer.torch.amp, 'GradScaler', fake_scaler)
    _, precision = trainer.configure_amp(
        TinyDQA().float(), torch.device('cuda'), requested_amp=True)
    assert precision == {
        'autocast_enabled': True,
        'grad_scaler_enabled': True,
        'native_fp16_trainable_parameters': False,
    }
    assert called == {'device_type': 'cuda', 'enabled': True}


def test_nonfinite_loss_fails_before_history_serialization():
    class NaNModel(TinyDQA):
        def forward(self, images, coords):
            del images, coords
            return {'quality': self.model.weight.reshape(1).expand(2) * float('nan')}

    model = NaNModel()
    optimizer = AdamW(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    batch = {
        'I': torch.zeros(2, 5, 3, 4, 4),
        'coords': torch.zeros(2, 5, 2),
        'mos': torch.zeros(2),
    }
    args = SimpleNamespace(
        stage='b1', rank_weight=0.15, local_weight=0.25,
        relation_weight=0.10)
    with pytest.raises(FloatingPointError, match='Non-finite training loss'):
        trainer.train_epoch(
            model, [batch], optimizer, scaler, torch.device('cpu'), args, None)


def test_json_writer_sanitizes_nonfinite_values(tmp_path):
    path = tmp_path / 'safe.json'
    trainer.write_json(path, {'loss': float('nan'), 'nested': [float('inf')]})
    assert json.loads(path.read_text()) == {'loss': None, 'nested': [None]}


class RecordingStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.calls = []

    def forward(self, images, coords):
        self.calls.append(images.detach().clone())
        batch, views = images.shape[:2]
        regions = views - 1
        quality = self.scale.expand(batch) + images.mean(
            dim=(1, 2, 3, 4))
        local_logits = self.scale + torch.zeros(
            batch, regions, 7, device=images.device)
        affinity = self.scale + torch.zeros(
            batch, regions, regions, device=images.device)
        return {
            'quality': quality,
            'local_artifact_logits': local_logits,
            'region_affinity': affinity,
        }


class RecordingTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, coords):
        del coords
        self.calls.append(images.detach().clone())
        regions = images.size(1) - 1
        return {
            'region_affinity': torch.ones(
                images.size(0), regions, regions, device=images.device)}


def test_full_uses_clean_for_mos_and_teacher_hetero_for_student():
    student = RecordingStudent()
    teacher = RecordingTeacher()
    optimizer = AdamW(student.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    clean = torch.zeros(2, 5, 3, 4, 4)
    hetero = torch.ones_like(clean)
    target = torch.tensor([0.2, 0.2])
    batch = {
        'I': clean,
        'I_hetero': hetero,
        'coords': torch.zeros(2, 5, 2),
        'mos': target,
        'artifact_label': torch.zeros(2, 4, dtype=torch.long),
    }
    args = SimpleNamespace(
        stage='full', rank_weight=0.15, local_weight=0.25,
        relation_weight=0.10)
    losses = trainer.train_epoch(
        student, [batch], optimizer, scaler, torch.device('cpu'),
        args, teacher)
    assert torch.equal(student.calls[0], clean)
    assert torch.equal(student.calls[1], hetero)
    assert torch.equal(teacher.calls[0], clean)
    assert losses['mos'] == pytest.approx(0.02)
    assert not list(teacher.parameters())


def test_metadata_is_not_forwarded_to_model():
    model = TinyDQA()
    batch = {
        'I': torch.zeros(2, 5, 3, 4, 4),
        'coords': torch.zeros(2, 5, 2),
        'raw_mos': torch.tensor([1.0, 2.0]),
        'image_path': ['a.png', 'b.png'],
        'content_id': ['a', 'b'],
        'algorithm_id': ['x', 'y'],
        'dataset': ['d', 'd'],
    }
    frame = trainer.predict(
        model, [batch], torch.device('cpu'),
        {'mos_min': 0.0, 'mos_max': 1.0}, 'val', 'checkpoint.pt')
    assert list(frame['content_id']) == ['a', 'b']
    assert len(frame) == 2


def test_stage_models_have_expected_prompt_and_aggregation():
    b1 = MeanPromptDQA('cpu', 'general', clip_model=FakeCLIP())
    a1 = MeanPromptDQA('cpu', 'dehaze', clip_model=FakeCLIP())
    a2 = HeteroLIQE('cpu', clip_model=FakeCLIP())
    assert b1.prompt_type == 'general'
    assert b1.text_features.shape == (5, 32)
    assert a1.prompt_type == 'dehaze'
    assert a1.text_features.shape == (5, 7, 32)
    assert hasattr(a2, 'aggregator')


def test_raw_rank_metrics_do_not_depend_on_logistic_fit(monkeypatch):
    target = np.array([1, 2, 3, 4, 5], dtype=float)
    prediction = np.array([5, 1, 4, 2, 3], dtype=float)
    expected = float(spearmanr(target, prediction).statistic)
    baseline = dqa_metrics.compute_dqa_metrics(target, prediction)
    assert baseline['raw_srocc'] == expected

    def fail_fit(*args, **kwargs):
        raise RuntimeError('forced fit failure')

    monkeypatch.setattr(dqa_metrics, 'curve_fit', fail_fit)
    fallback = dqa_metrics.compute_dqa_metrics(target, prediction)
    assert fallback['raw_srocc'] == expected
    assert fallback['raw_krocc'] == baseline['raw_krocc']
    assert fallback['logistic_fit_method'] == 'raw_prediction_fallback'


def test_evaluate_script_has_no_training_or_split_selection_code():
    source = Path('evaluate_dqa.py').read_text()
    tree = ast.parse(source)
    called_attributes = {
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert 'backward' not in called_attributes
    assert 'step' not in called_attributes
    assert 'train_csv' not in source
    assert 'val_csv' not in source
    assert 'curve_fit' not in source


def test_full_checkpoint_missing_head_key_is_rejected(tmp_path, monkeypatch):
    model = HeteroLIQE('cpu', clip_model=FakeCLIP())
    state = model.state_dict()
    state.pop('aggregator.visual_proj.weight')
    checkpoint = tmp_path / 'incomplete.pt'
    torch.save({'model_state_dict': state}, checkpoint)
    monkeypatch.setattr(
        hetero_module, '_make_clip',
        lambda device, checkpoint_state=None, is_full=None, clip_model=None:
        FakeCLIP())
    with pytest.raises(RuntimeError, match='must match every'):
        HeteroLIQE('cpu', checkpoint)
