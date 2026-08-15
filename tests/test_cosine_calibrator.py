import torch
import torch.nn.functional as F

from local_artifact_calibrator import PromptInitializedCosineCalibrator


def test_prompt_initialized_cosine_calibrator_init_and_gradient():
    text = F.normalize(torch.randn(7, 32), dim=-1)
    model = PromptInitializedCosineCalibrator(text)
    assert torch.equal(model.prototypes, text)
    assert model.bias.abs().max().item() == 0
    assert model.temperature().item() == 10.0
    features = torch.randn(2, 4, 32)
    logits = model(features)
    assert logits.shape == (2, 4, 7)
    assert torch.isfinite(logits).all()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = F.cross_entropy(logits.flatten(0, 1), torch.randint(0, 7, (8,)))
    before = model.prototypes.detach().clone()
    opt.zero_grad(); loss.backward(); opt.step()
    assert not torch.equal(before, model.prototypes)
    assert 1 <= model.temperature().item() <= 30
