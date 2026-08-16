import json
import sys

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from CalibratedLIQE import C0BGuidedLIQE, coordinate_adjacency
from HeteroLIQE import MeanPromptDQA
from local_artifact_calibrator import PromptInitializedCosineCalibrator
from tests.test_shapes import FakeCLIP
from train_lac_src import checkpoint_payload, restore_training_state, args_parser


def make_c0b_checkpoint(tmp_path):
    torch.manual_seed(12)
    clip_model = FakeCLIP()
    base = C0BGuidedLIQE(
        'cpu', None, _write_empty_c0b(tmp_path, clip_model, None),
        clip_model=clip_model)
    path = tmp_path / 'c0b.pt'
    torch.save({'epoch': 13, 'model_state_dict':
                base.artifact_calibrator.state_dict()}, path)
    return path


def _write_empty_c0b(tmp_path, clip_model, unused):
    # Build a prompt-shaped state without requiring a real CLIP checkpoint.
    del unused
    path = tmp_path / 'seed_c0b.pt'
    # C0BGuidedLIQE needs the state only after it has made its prompt buffers;
    # an initial temporary calibrator is supplied by the caller below.
    torch.save({'model_state_dict': PromptInitializedCosineCalibrator(
        torch.randn(7, clip_model.visual.output_dim)).state_dict()}, path)
    return path


def test_c1_c2_load_identical_c0b_state_and_c2_zero_delta(tmp_path):
    torch.manual_seed(4)
    clip_model = FakeCLIP()
    from CalibratedLIQE import CalibratedLIQE
    seed_model = CalibratedLIQE('cpu', clip_model=clip_model)
    c0b_path = tmp_path / 'c0b.pt'
    torch.save({'epoch': 13, 'model_state_dict':
                PromptInitializedCosineCalibrator(
                    seed_model.artifact_text_features).state_dict()}, c0b_path)
    c1 = C0BGuidedLIQE('cpu', None, c0b_path, False, clip_model=clip_model)
    c2 = C0BGuidedLIQE('cpu', None, c0b_path, True, clip_model=clip_model)
    for key in c1.artifact_calibrator.state_dict():
        assert torch.equal(c1.artifact_calibrator.state_dict()[key],
                           c2.artifact_calibrator.state_dict()[key])
    images = torch.randn(2, 5, 3, 224, 224)
    coords = torch.tensor([[[.5, .5], [.1, .1], [.9, .1], [.1, .9], [.9, .9]]]).repeat(2, 1, 1)
    with torch.no_grad():
        output = c2(images, coords)
    assert torch.allclose(output['quality'], output['base_quality'], atol=1e-6, rtol=0)
    assert output['delta_quality'].abs().max().item() == 0.0
    assert c2.alpha_mu.item() == c2.alpha_sigma.item() == c2.alpha_edge.item() == 0.0


def test_c1_clean_joint_logits_are_a1_exact_and_hetero_ce_is_local_only(tmp_path):
    torch.manual_seed(5)
    clip_model = FakeCLIP()
    from CalibratedLIQE import CalibratedLIQE
    seed_model = CalibratedLIQE('cpu', clip_model=clip_model)
    c0b_path = tmp_path / 'c0b.pt'
    torch.save({'model_state_dict': PromptInitializedCosineCalibrator(
        seed_model.artifact_text_features).state_dict()}, c0b_path)
    c1 = C0BGuidedLIQE('cpu', None, c0b_path, False, clip_model=clip_model)
    a1 = MeanPromptDQA('cpu', 'dehaze', clip_model=clip_model)
    images = torch.randn(2, 5, 3, 224, 224)
    coords = torch.rand(2, 5, 2)
    c1_output = c1(images, coords)
    a1_output = a1(images, coords)
    assert torch.allclose(c1_output['base_joint_logits'],
                          a1_output['joint_logits'], atol=1e-6, rtol=0)
    clean_quality = c1_output['quality']
    clean_quality.register_hook(lambda grad: (_ for _ in ()).throw(
        AssertionError('clean MOS branch received hetero-only CE gradient')))
    hetero = c1.local_artifact_outputs(images[:, 1:])
    F.cross_entropy(hetero[2].flatten(0, 1), torch.zeros(8, dtype=torch.long)).backward()


def test_c2_edge_uses_coordinate_geometry_after_reordering():
    coords = torch.tensor([[[.1, .1], [.9, .1], [.1, .9], [.9, .9]]])
    permuted = coords[:, [2, 0, 3, 1]]
    first = coordinate_adjacency(coords)
    second = coordinate_adjacency(permuted)
    first_lengths = sorted(torch.norm(
        coords[:, first[0, 0]] - coords[:, first[0, 1]], dim=-1).flatten().tolist())
    second_lengths = sorted(torch.norm(
        permuted[:, second[0, 0]] - permuted[:, second[0, 1]], dim=-1).flatten().tolist())
    assert first_lengths == second_lengths


def test_c1_c2_cli_accepts_unreadable_test_path_without_test_mode(tmp_path):
    args = args_parser([
        '--stage', 'c1', '--train-csv', 'train.csv', '--val-csv', 'val.csv',
        '--test-csv', str(tmp_path / 'does-not-exist-test.csv'),
        '--image-root', 'images', '--dataset', 'SHRQ-Regular',
        '--liqe-ckpt', 'weights.pt', '--c0b-checkpoint', 'c0b.pt',
        '--c0b-audit', 'audit.json', '--c0b-manifest', 'manifest.json',
        '--normalization', 'normalization.json', '--test-after-selection', 'false'])
    assert args.test_after_selection == 'false'
    assert args.test_csv and not (tmp_path / 'does-not-exist-test.csv').exists()


def test_checkpoint_resume_restores_optimizer_scheduler_epoch_and_best(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = AdamW(model.parameters(), lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=5)
    loss = model(torch.ones(2, 2)).sum()
    loss.backward(); optimizer.step(); scheduler.step()
    path = tmp_path / 'resume.pt'
    args = args_parser([
        '--stage', 'c1', '--train-csv', 'train.csv', '--val-csv', 'val.csv',
        '--image-root', 'images', '--dataset', 'x', '--liqe-ckpt', 'w',
        '--c0b-checkpoint', 'c0b', '--c0b-audit', 'audit',
        '--c0b-manifest', 'manifest', '--normalization', 'norm'])
    torch.save(checkpoint_payload(model, optimizer, scheduler, 3, .87, args), path)
    restored = torch.nn.Linear(2, 1)
    restored_optimizer = AdamW(restored.parameters(), lr=.5)
    restored_scheduler = CosineAnnealingLR(restored_optimizer, T_max=9)
    start, best = restore_training_state(
        path, restored, restored_optimizer, restored_scheduler, 'cpu')
    assert start == 4 and best == .87
    assert restored_optimizer.state_dict()['state']
    assert restored_scheduler.last_epoch == scheduler.last_epoch
    for expected, actual in zip(model.parameters(), restored.parameters()):
        assert torch.equal(expected, actual)
