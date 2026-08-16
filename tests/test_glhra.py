import ast
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from HeteroLIQE import GLHRAB1, MeanPromptDQA
from train_cross_database import checkpoint_payload, restore_training_state
from tests.test_shapes import FakeCLIP


def paired_models():
    h0 = MeanPromptDQA('cpu', 'general', clip_model=FakeCLIP())
    h1 = GLHRAB1('cpu', clip_model=FakeCLIP())
    h1.model.load_state_dict(h0.model.state_dict(), strict=True)
    h1.text_features.copy_(h0.text_features)
    h0.freeze_backbone(3)
    h1.freeze_backbone(3)
    return h0, h1


def test_glhra_shapes_population_std_and_zero_initial_equivalence():
    h0, h1 = paired_models()
    images, coords = torch.randn(2, 5, 3, 224, 224), torch.rand(2, 5, 2)
    with torch.no_grad():
        base, residual = h0(images, coords), h1(images, coords)
    assert residual['global_feature'].shape == (2, 32)
    assert residual['local_mean'].shape == (2, 32)
    assert residual['local_std'].shape == (2, 32)
    assert residual['local_gap'].shape == (2, 32)
    assert residual['heterogeneity'].shape == (2, 96)
    assert torch.allclose(
        residual['local_std'],
        residual['local_features'].std(1, unbiased=False))
    assert torch.isfinite(residual['heterogeneity']).all()
    assert (residual['quality'] - base['quality']).abs().max().item() == 0.0
    assert h1.adapter_w2.weight.abs().max().item() == 0.0
    assert h1.adapter_w2.bias.abs().max().item() == 0.0


def test_glhra_w2_gradient_and_delta_change_after_step_without_extra_encoder_call():
    _, h1 = paired_models()
    count = {'calls': 0}
    original = h1.model.encode_image
    def counted(images):
        count['calls'] += 1
        return original(images)
    h1.model.encode_image = counted
    images, coords, target = torch.randn(2, 5, 3, 224, 224), torch.rand(2, 5, 2), torch.tensor([.2, .8])
    output = h1(images, coords)
    assert count['calls'] == 1
    loss = F.smooth_l1_loss(output['quality'], target)
    optimizer = torch.optim.AdamW([p for p in h1.parameters() if p.requires_grad], lr=1e-3)
    optimizer.zero_grad(); loss.backward()
    assert torch.isfinite(h1.adapter_w2.weight.grad).all()
    optimizer.step()
    assert h1.adapter_w2.weight.abs().max().item() > 0.0


def test_glhra_forward_signature_and_train_entry_have_no_test_loader():
    assert list(__import__('inspect').signature(GLHRAB1.forward).parameters) == ['self', 'x', 'coords']
    source = Path('train_cross_database.py').read_text()
    assert "choices=('b1', 'a1', 'h0', 'h1')" in source
    assert "add_argument('--test-csv'" not in source
    tree = ast.parse(Path('scripts/glhra_train_smoke.py').read_text())
    calls = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert 'backward' in calls  # smoke explicitly validates one finite CPU gradient


def test_glhra_checkpoint_resume_restores_adapter_optimizer_scheduler_and_epoch(tmp_path):
    _, model = paired_models()
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=12)
    with torch.no_grad():
        model.adapter_w2.weight.fill_(.25)
    args = type('Args', (), {'stage': 'h1'})()
    path = tmp_path / 'resume.pt'
    torch.save(checkpoint_payload(model, optimizer, scheduler, 2, .4, args), path)
    with torch.no_grad():
        model.adapter_w2.weight.zero_()
    restored = restore_training_state(path, model, optimizer, scheduler, torch.device('cpu'))
    assert restored == {'start_epoch': 3, 'data_order_epoch': 3, 'best_val_raw_srocc': .4}
    assert model.adapter_w2.weight.abs().max().item() == .25
