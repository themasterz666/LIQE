import torch

from HeteroLIQE import A2RLIQE, MeanPromptDQA
from tests.test_shapes import FakeCLIP


def make_inputs():
    torch.manual_seed(7)
    images = torch.randn(2, 5, 3, 224, 224)
    coords = torch.tensor([
        [[0.5, 0.5], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]],
        [[0.5, 0.5], [0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]],
    ])
    return images, coords


def test_a2r_initial_joint_logits_match_a1_and_delta_is_zero():
    clip_model = FakeCLIP()
    a1 = MeanPromptDQA('cpu', 'dehaze', clip_model=clip_model).eval()
    a2r = A2RLIQE('cpu', clip_model=clip_model).eval()
    images, coords = make_inputs()
    with torch.no_grad():
        a1_output = a1(images, coords)
        a2r_output = a2r(images, coords)
    assert torch.allclose(
        a2r_output['base_joint_logits'], a1_output['joint_logits'],
        atol=1e-6, rtol=0)
    assert torch.allclose(
        a2r_output['joint_logits'], a1_output['joint_logits'],
        atol=1e-6, rtol=0)
    assert a2r_output['delta_logits'].abs().max().item() == 0.0


def test_a2r_delta_head_receives_gradient_and_uses_coordinates():
    clip_model = FakeCLIP()
    a2r = A2RLIQE('cpu', clip_model=clip_model)
    images, coords = make_inputs()
    output = a2r(images, coords)
    output['quality'].sum().backward()
    final_layer = a2r.residual_aggregator.delta_head[-1]
    assert final_layer.weight.grad is not None
    assert final_layer.weight.grad.abs().sum().item() > 0

    # Make the otherwise zero residual visible without altering the A1 base.
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.zero_()
        final_layer.weight[0, 0] = 1.0
        first = a2r(images, coords)
        moved_coords = coords.clone()
        moved_coords[:, 1:, 0] = 1.0 - moved_coords[:, 1:, 0]
        second = a2r(images, moved_coords)
    assert torch.allclose(
        first['base_joint_logits'], second['base_joint_logits'],
        atol=1e-6, rtol=0)
    assert not torch.allclose(first['delta_logits'], second['delta_logits'])


def test_a2r_grid3_initial_joint_logits_match_a1():
    torch.manual_seed(11)
    clip_model = FakeCLIP()
    a1 = MeanPromptDQA('cpu', 'dehaze', clip_model=clip_model).eval()
    a2r = A2RLIQE('cpu', clip_model=clip_model).eval()
    images = torch.randn(2, 10, 3, 224, 224)
    coords = torch.rand(2, 10, 2)
    with torch.no_grad():
        a1_output = a1(images, coords)
        a2r_output = a2r(images, coords)
    assert a2r_output['joint_logits'].shape == (2, 5, 7)
    assert torch.allclose(
        a2r_output['joint_logits'], a1_output['joint_logits'],
        atol=1e-6, rtol=0)
    assert a2r_output['delta_logits'].abs().max().item() == 0.0
