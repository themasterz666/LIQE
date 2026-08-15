import torch
import torch.nn as nn

from DQA_Loss import HeteroDQALoss
from HeteroLIQE import HeteroLIQE


class FakeCLIP(nn.Module):
    def __init__(self, feature_dim=32):
        super().__init__()
        self.visual = nn.Module()
        self.visual.output_dim = feature_dim
        self.visual.transformer = nn.Module()
        self.visual.transformer.resblocks = nn.ModuleList([
            nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.ReLU())
            for _ in range(4)])
        self.visual.ln_post = nn.LayerNorm(feature_dim)
        self.visual.proj = nn.Parameter(torch.eye(feature_dim))
        self.image_projection = nn.Linear(3, feature_dim)
        self.token_embedding = nn.Embedding(50000, feature_dim)
        self.transformer = nn.Linear(feature_dim, feature_dim)
        self.ln_final = nn.LayerNorm(feature_dim)
        self.positional_embedding = nn.Parameter(torch.zeros(77, feature_dim))
        self.text_projection = nn.Parameter(torch.eye(feature_dim))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def encode_image(self, images):
        pooled = images.mean(dim=(-2, -1))
        feature = self.image_projection(pooled)
        for block in self.visual.transformer.resblocks:
            feature = block(feature)
        return self.visual.ln_post(feature) @ self.visual.proj

    def encode_text(self, tokens):
        embedded = self.token_embedding(tokens).mean(dim=1)
        return self.ln_final(self.transformer(embedded)) @ self.text_projection


def test_model_shapes_and_loss_backward():
    model = HeteroLIQE('cpu', clip_model=FakeCLIP())
    model.freeze_backbone(last_n_blocks=3)
    images = torch.randn(2, 10, 3, 224, 224)
    coords = torch.rand(2, 10, 2)
    clean = model(images, coords)
    hetero = model(images * 0.9, coords)

    assert clean['quality'].shape == (2,)
    assert clean['quality_prob'].shape == (2, 5)
    assert clean['joint_logits'].shape == (2, 5, 7)
    assert clean['joint_prob'].shape == (2, 5, 7)
    assert clean['region_weights'].shape == (2, 9)
    assert clean['local_artifact_logits'].shape == (2, 9, 7)
    assert clean['region_features'].shape == (2, 9, 32)
    assert clean['region_affinity'].shape == (2, 9, 9)

    target = torch.tensor([0.2, 0.8])
    labels = torch.randint(0, 7, (2, 9))
    criterion = HeteroDQALoss()
    loss, values = criterion(
        clean, target, hetero, labels, clean['region_affinity'])
    assert loss.ndim == 0
    assert set(values) == {'total', 'mos', 'rank', 'local', 'relation'}
    loss.backward()
    assert model.aggregator.visual_proj.weight.grad is not None


def test_invalid_view_shape_is_clear():
    model = HeteroLIQE('cpu', clip_model=FakeCLIP())
    try:
        model(torch.randn(2, 3, 224, 224), torch.rand(2, 2))
    except ValueError as error:
        assert '[B,V,3,224,224]' in str(error)
    else:
        raise AssertionError('Expected invalid shape to raise ValueError')
