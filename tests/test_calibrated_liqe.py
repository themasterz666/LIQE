import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from CalibratedLIQE import ARTIFACT_SEVERITY, CalibratedLIQE, coordinate_adjacency
from HeteroLIQE import MeanPromptDQA
from ImageDataset_DQA import calibration_content_split
from tests.test_shapes import FakeCLIP


def grid_coords(size):
    values = torch.linspace(0.1, 0.9, size)
    return torch.tensor([
        [x, y] for y in values for x in values], dtype=torch.float32)


def test_calibrated_initialization_matches_a1_and_is_zero():
    clip_model = FakeCLIP()
    a1 = MeanPromptDQA('cpu', 'dehaze', clip_model=clip_model).eval()
    model = CalibratedLIQE(
        'cpu', use_spatial_stats=True, clip_model=clip_model).eval()
    images = torch.randn(2, 5, 3, 224, 224)
    coords = torch.stack([torch.cat([
        torch.tensor([[0.5, 0.5]]), grid_coords(2)]), torch.cat([
        torch.tensor([[0.5, 0.5]]), grid_coords(2)])])
    with torch.no_grad():
        base = a1(images, coords)
        output = model(images, coords)
    assert torch.allclose(
        output['base_joint_logits'], base['joint_logits'], atol=1e-6, rtol=0)
    assert torch.allclose(output['base_quality'], base['quality'], atol=1e-6, rtol=0)
    assert torch.allclose(output['quality'], base['quality'], atol=1e-6, rtol=0)
    assert model.artifact_delta.weight.abs().max().item() == 0.0
    assert model.artifact_delta.bias.abs().max().item() == 0.0
    assert output['stats_coefficients'].abs().max().item() == 0.0
    assert ARTIFACT_SEVERITY == (0.00, 0.85, 1.00, 0.75, 0.60, 0.65, 0.60)


def test_calibration_and_quality_gradients_reach_required_parameters():
    model = CalibratedLIQE('cpu', use_spatial_stats=True, clip_model=FakeCLIP())
    model.freeze_for_dqa(True)
    local = torch.randn(2, 4, 3, 224, 224)
    _, _, calibrated, _ = model.local_artifact_outputs(local)
    F.cross_entropy(calibrated.flatten(0, 1), torch.randint(0, 7, (8,))).backward()
    assert torch.isfinite(model.artifact_delta.weight.grad).all()

    model.zero_grad(set_to_none=True)
    images = torch.randn(2, 5, 3, 224, 224)
    coords = torch.stack([torch.cat([
        torch.tensor([[0.5, 0.5]]), grid_coords(2)]), torch.cat([
        torch.tensor([[0.5, 0.5]]), grid_coords(2)])])
    output = model(images, coords)
    F.smooth_l1_loss(output['quality'], torch.tensor([0.2, 0.8])).backward()
    last_block = model.model.visual.transformer.resblocks[-1][0].weight
    assert last_block.grad is not None and torch.isfinite(last_block.grad).all()
    assert model.alpha_mu.grad is not None and torch.isfinite(model.alpha_mu.grad)
    assert model.alpha_sigma.grad is not None and torch.isfinite(model.alpha_sigma.grad)
    assert model.alpha_edge.grad is not None and torch.isfinite(model.alpha_edge.grad)


def test_coordinate_adjacency_uses_geometry_not_tensor_order():
    coords2 = grid_coords(2)
    edges2 = coordinate_adjacency(coords2.unsqueeze(0))
    assert edges2.shape == (1, 2, 4)
    coords3 = grid_coords(3)
    edges3 = coordinate_adjacency(coords3.unsqueeze(0))
    assert edges3.shape == (1, 2, 12)
    permutation = torch.tensor([3, 1, 2, 0])
    shuffled = coordinate_adjacency(coords2[permutation].unsqueeze(0))
    original_lengths = sorted(
        torch.norm(coords2[edges2[0, 0]] - coords2[edges2[0, 1]],
                   dim=1).tolist())
    shuffled_lengths = sorted(torch.norm(
        coords2[permutation][shuffled[0, 0]] -
        coords2[permutation][shuffled[0, 1]],
        dim=1).tolist())
    assert original_lengths == shuffled_lengths


def test_calibration_content_split_is_disjoint(tmp_path):
    frame = pd.DataFrame({
        'image_path': [f'{i}.png' for i in range(10)],
        'mos': np.linspace(0, 1, 10),
        'content_id': [f'content-{i}' for i in range(10)],
        'algorithm_id': ['m'] * 10,
        'dataset': ['train-only'] * 10,
    })
    csv = tmp_path / 'train.csv'
    frame.to_csv(csv, index=False)
    train, holdout = calibration_content_split(csv, seed=20)
    assert train.isdisjoint(holdout)
    assert train | holdout == set(frame['content_id'])
