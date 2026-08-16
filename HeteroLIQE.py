from collections import OrderedDict

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from dehaze_prompts import (
    artifacts, artifact_templates, joint_templates, qualitys,
    tokenize_artifact_prompts, tokenize_joint_prompts,
)


GENERAL_QUALITIES = ['bad', 'poor', 'fair', 'good', 'perfect']


def _checkpoint_state(path, device):
    if path is None:
        return None, None
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f'Unsupported checkpoint type: {type(payload).__name__}')
    state = payload.get('model_state_dict', payload.get('state_dict', payload))
    if not isinstance(state, dict) or not state:
        raise ValueError('Checkpoint does not contain a non-empty state dict')
    state = OrderedDict(
        (key.removeprefix('module.'), value) for key, value in state.items())
    is_full = any(
        key.startswith(('model.', 'aggregator.', 'score_residual.'))
        for key in state)
    return state, is_full


def _clip_state(state, is_full):
    if state is None:
        return None
    if not is_full:
        return OrderedDict(state)
    return OrderedDict(
        (key.removeprefix('model.'), value)
        for key, value in state.items() if key.startswith('model.'))


def _report_load(label, incompatible, total_keys, loaded_keys):
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    print(
        f'{label}: loaded={loaded_keys}/{total_keys}, '
        f'missing={len(missing)}, unexpected={len(unexpected)}')
    if missing:
        print(f'{label} missing keys: {missing}')
    if unexpected:
        print(f'{label} unexpected keys: {unexpected}')


def _make_clip(device, checkpoint_state=None, is_full=None, clip_model=None):
    if clip_model is not None:
        model = clip_model
    else:
        backbone_state = _clip_state(checkpoint_state, is_full)
        if backbone_state:
            model = clip.model.build_model(dict(backbone_state))
        else:
            model, _ = clip.load('ViT-B/32', device=device, jit=False)
    model = model.to(device)
    if torch.device(device).type == 'cpu':
        model = model.float()
    return model


def _load_backbone(model, state, is_full):
    backbone_state = _clip_state(state, is_full)
    if not backbone_state:
        return
    incompatible = model.load_state_dict(backbone_state, strict=False)
    matched = len(model.state_dict()) - len(incompatible.missing_keys)
    _report_load(
        'CLIP checkpoint', incompatible, len(model.state_dict()), matched)
    if matched < max(1, int(0.8 * len(model.state_dict()))):
        raise RuntimeError('Checkpoint matched less than 80% of CLIP parameters')


def _freeze_clip_backbone(model, last_n_blocks=3):
    if last_n_blocks < 0:
        raise ValueError('last_n_blocks must be non-negative')
    for parameter in model.parameters():
        parameter.requires_grad = False
    blocks = model.visual.transformer.resblocks
    for block in blocks[max(0, len(blocks) - last_n_blocks):]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in model.visual.ln_post.parameters():
        parameter.requires_grad = True
    if isinstance(model.visual.proj, nn.Parameter):
        model.visual.proj.requires_grad = True
    elif model.visual.proj is not None:
        for parameter in model.visual.proj.parameters():
            parameter.requires_grad = True


def _validate_views(x, coords=None):
    if x.ndim != 5:
        raise ValueError(
            f'Expected I with shape [B,V,3,224,224], got {tuple(x.shape)}')
    if x.size(1) < 2 or x.size(2) != 3 or tuple(x.shape[-2:]) != (224, 224):
        raise ValueError(
            f'Expected at least two RGB 224x224 views, got {tuple(x.shape)}')
    if coords is not None and (
            coords.ndim != 3 or coords.shape[:2] != x.shape[:2]
            or coords.size(2) != 2):
        raise ValueError(
            'coords must have shape [B,V,2] matching the image views; '
            f'got {tuple(coords.shape)} for {tuple(x.shape)}')


class SpatialHeterogeneousAggregator(nn.Module):
    def __init__(self, feature_dim):
        super(SpatialHeterogeneousAggregator, self).__init__()
        hidden_dim = 256
        self.visual_proj = nn.Linear(feature_dim, hidden_dim)
        self.prompt_proj = nn.Linear(feature_dim, hidden_dim)
        self.position_proj = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, hidden_dim),
        )
        self.importance = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, feature_dim),
        )

    def forward(self, global_feature, local_features, prompt_context, coords):
        tokens = self.visual_proj(local_features)
        tokens = tokens + self.prompt_proj(prompt_context)
        tokens = tokens + self.position_proj(coords)

        importance = self.importance(tokens).squeeze(-1)
        weights = F.softmax(importance, dim=1)
        local_mean = torch.sum(weights.unsqueeze(-1) * local_features, dim=1)
        local_var = torch.sum(
            weights.unsqueeze(-1)
            * (local_features - local_mean.unsqueeze(1)) ** 2, dim=1)
        local_std = torch.sqrt(local_var + 1e-6)

        feature = torch.cat([global_feature, local_mean, local_std], dim=1)
        feature = global_feature + self.fusion(feature)
        return feature, weights


class HeteroLIQE(nn.Module):
    def __init__(self, device, ckpt=None, clip_model=None):
        super(HeteroLIQE, self).__init__()
        state, is_full = _checkpoint_state(ckpt, device)
        self.model = _make_clip(device, state, is_full, clip_model)
        if state is not None:
            _load_backbone(self.model, state, is_full)

        feature_dim = self.model.visual.output_dim
        self.aggregator = SpatialHeterogeneousAggregator(feature_dim)
        self.score_residual = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 1),
        )
        self.device = torch.device(device)

        joint_tokens = tokenize_joint_prompts(device)
        artifact_tokens = tokenize_artifact_prompts(device)
        with torch.no_grad():
            joint_features = self.model.encode_text(joint_tokens).float()
            artifact_features = self.model.encode_text(artifact_tokens).float()

        expected_joint = len(qualitys) * len(artifacts) * len(joint_templates)
        if joint_features.size(0) != expected_joint:
            raise RuntimeError('Joint prompt order/shape validation failed')
        joint_features = joint_features.view(
            len(qualitys), len(artifacts), len(joint_templates), -1).mean(2)
        artifact_features = artifact_features.view(
            len(artifacts), len(artifact_templates), -1).mean(1)
        self.register_buffer(
            'joint_text_features', F.normalize(joint_features, dim=-1))
        self.register_buffer(
            'artifact_text_features', F.normalize(artifact_features, dim=-1))

        if is_full:
            incompatible = self.load_state_dict(state, strict=False)
            matched = len(self.state_dict()) - len(incompatible.missing_keys)
            _report_load(
                'HeteroLIQE checkpoint', incompatible,
                len(self.state_dict()), matched)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    'Full HeteroLIQE checkpoint must match every model, '
                    'aggregator, score head, and prompt-buffer key')

    def freeze_backbone(self, last_n_blocks=3):
        _freeze_clip_backbone(self.model, last_n_blocks)
        for module in (self.aggregator, self.score_residual):
            for parameter in module.parameters():
                parameter.requires_grad = True

    def forward(self, x, coords):
        _validate_views(x, coords)
        batch_size, num_view = x.shape[:2]
        flat = x.reshape(-1, *x.shape[2:])

        image_features = self.model.encode_image(flat).float()
        image_features = F.normalize(image_features, dim=1)
        image_features = image_features.view(batch_size, num_view, -1)

        global_feature = image_features[:, 0]
        local_features = image_features[:, 1:]
        local_coords = coords[:, 1:].to(
            device=local_features.device, dtype=local_features.dtype)

        logit_scale = self.model.logit_scale.exp().float()
        local_artifact_logits = (
            logit_scale * local_features @ self.artifact_text_features.t())
        local_artifact_prob = F.softmax(local_artifact_logits, dim=-1)
        prompt_context = local_artifact_prob @ self.artifact_text_features

        fused_feature, region_weights = self.aggregator(
            global_feature, local_features, prompt_context, local_coords)
        fused_feature = F.normalize(fused_feature, dim=1)

        joint_logits = logit_scale * torch.einsum(
            'bd,qad->bqa', fused_feature, self.joint_text_features)
        joint_prob = F.softmax(joint_logits.flatten(1), dim=1)
        joint_prob = joint_prob.view(-1, len(qualitys), len(artifacts))
        quality_prob = joint_prob.sum(2)

        levels = torch.linspace(
            0, 1, len(qualitys), device=x.device, dtype=quality_prob.dtype)
        quality = torch.sum(quality_prob * levels.unsqueeze(0), dim=1)
        quality = quality + 0.1 * torch.tanh(
            self.score_residual(fused_feature).squeeze(1))

        region_affinity = local_features @ local_features.transpose(1, 2)
        return {
            'quality': quality,
            'quality_prob': quality_prob,
            'joint_logits': joint_logits,
            'joint_prob': joint_prob,
            'region_weights': region_weights,
            'local_artifact_logits': local_artifact_logits,
            'region_features': local_features,
            'region_affinity': region_affinity,
        }


class ResidualSpatialHeterogeneousAggregator(nn.Module):
    """Predict a zero-initialized residual over A1 joint prompt logits."""

    def __init__(self, feature_dim, quality_count, artifact_count):
        super(ResidualSpatialHeterogeneousAggregator, self).__init__()
        hidden_dim = 256
        self.visual_proj = nn.Linear(feature_dim, hidden_dim)
        self.prompt_proj = nn.Linear(feature_dim, hidden_dim)
        self.position_proj = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, hidden_dim),
        )
        self.importance = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(feature_dim * 2 + 2),
            nn.Linear(feature_dim * 2 + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, quality_count * artifact_count),
        )
        # This makes A2R exactly A1 at initialization: delta logits are zero.
        self.delta_head[-1].weight.data.zero_()
        self.delta_head[-1].bias.data.zero_()

    def forward(self, local_features, prompt_context, coords):
        tokens = self.visual_proj(local_features)
        tokens = tokens + self.prompt_proj(prompt_context)
        tokens = tokens + self.position_proj(coords)
        weights = F.softmax(self.importance(tokens).squeeze(-1), dim=1)

        local_mean = torch.sum(weights.unsqueeze(-1) * local_features, dim=1)
        local_var = torch.sum(
            weights.unsqueeze(-1)
            * (local_features - local_mean.unsqueeze(1)) ** 2, dim=1)
        local_std = torch.sqrt(local_var + 1e-6)
        weighted_coords = torch.sum(weights.unsqueeze(-1) * coords, dim=1)
        delta_input = torch.cat(
            [local_mean, local_std, weighted_coords], dim=1)
        return self.delta_head(delta_input), weights


class A2RLIQE(nn.Module):
    """A1-compatible residual spatial heterogeneous DQA model.

    The base is the arithmetic mean of A1 patch-level joint pre-softmax logits.
    The spatial branch only adds a zero-initialized residual to those logits.
    """

    def __init__(self, device, ckpt=None, clip_model=None):
        super(A2RLIQE, self).__init__()
        state, is_full = _checkpoint_state(ckpt, device)
        self.model = _make_clip(device, state, is_full, clip_model)
        if state is not None:
            _load_backbone(self.model, state, is_full)
        self.device = torch.device(device)
        feature_dim = self.model.visual.output_dim

        joint_tokens = tokenize_joint_prompts(device)
        artifact_tokens = tokenize_artifact_prompts(device)
        with torch.no_grad():
            joint_features = self.model.encode_text(joint_tokens).float()
            artifact_features = self.model.encode_text(artifact_tokens).float()
        expected_joint = len(qualitys) * len(artifacts) * len(joint_templates)
        if joint_features.size(0) != expected_joint:
            raise RuntimeError('Joint prompt order/shape validation failed')
        joint_features = joint_features.view(
            len(qualitys), len(artifacts), len(joint_templates), -1).mean(2)
        artifact_features = artifact_features.view(
            len(artifacts), len(artifact_templates), -1).mean(1)
        self.register_buffer(
            'joint_text_features', F.normalize(joint_features, dim=-1))
        self.register_buffer(
            'artifact_text_features', F.normalize(artifact_features, dim=-1))
        self.residual_aggregator = ResidualSpatialHeterogeneousAggregator(
            feature_dim, len(qualitys), len(artifacts))

        if is_full:
            incompatible = self.load_state_dict(state, strict=False)
            matched = len(self.state_dict()) - len(incompatible.missing_keys)
            _report_load(
                'A2RLIQE checkpoint', incompatible,
                len(self.state_dict()), matched)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    'Full A2RLIQE checkpoint must match every backbone, '
                    'residual aggregator, and prompt-buffer key')

    def freeze_backbone(self, last_n_blocks=3):
        _freeze_clip_backbone(self.model, last_n_blocks)
        for parameter in self.residual_aggregator.parameters():
            parameter.requires_grad = True

    def forward(self, x, coords):
        _validate_views(x, coords)
        batch_size, num_view = x.shape[:2]
        features = self.model.encode_image(
            x.reshape(-1, *x.shape[2:])).float()
        features = F.normalize(features, dim=-1)
        image_features = features.view(batch_size, num_view, -1)
        scale = self.model.logit_scale.exp().float()

        # Exact A1 base: mean all global + ordered local patch joint logits.
        view_joint_logits = scale * torch.einsum(
            'bd,qad->bqa', features, self.joint_text_features)
        base_joint_logits = view_joint_logits.view(
            batch_size, num_view, len(qualitys), len(artifacts)).mean(1)

        local_features = image_features[:, 1:]
        local_coords = coords[:, 1:].to(
            device=local_features.device, dtype=local_features.dtype)
        local_artifact_logits = (
            scale * local_features @ self.artifact_text_features.t())
        local_artifact_prob = F.softmax(local_artifact_logits, dim=-1)
        prompt_context = local_artifact_prob @ self.artifact_text_features
        delta_flat, region_weights = self.residual_aggregator(
            local_features, prompt_context, local_coords)
        delta_logits = delta_flat.view(
            batch_size, len(qualitys), len(artifacts))
        joint_logits = base_joint_logits + delta_logits
        joint_prob = F.softmax(joint_logits.flatten(1), dim=1).view_as(
            joint_logits)
        quality_prob = joint_prob.sum(-1)
        levels = torch.linspace(
            0, 1, len(qualitys), device=x.device,
            dtype=quality_prob.dtype)
        quality = torch.sum(quality_prob * levels.unsqueeze(0), dim=1)
        region_affinity = local_features @ local_features.transpose(1, 2)
        return {
            'quality': quality,
            'quality_prob': quality_prob,
            'base_joint_logits': base_joint_logits,
            'delta_logits': delta_logits,
            'joint_logits': joint_logits,
            'joint_prob': joint_prob,
            'region_weights': region_weights,
            'local_artifact_logits': local_artifact_logits,
            'region_features': local_features,
            'region_affinity': region_affinity,
        }


class MeanPromptDQA(nn.Module):
    """Patch-logit mean baseline for B1 and dehaze-prompt A1."""

    def __init__(self, device, prompt_type='general', ckpt=None, clip_model=None):
        super(MeanPromptDQA, self).__init__()
        if prompt_type not in ('general', 'dehaze'):
            raise ValueError("prompt_type must be 'general' or 'dehaze'")
        state, is_full = _checkpoint_state(ckpt, device)
        self.model = _make_clip(device, state, is_full, clip_model)
        if state is not None:
            _load_backbone(self.model, state, is_full)
        self.prompt_type = prompt_type
        self.device = torch.device(device)

        if prompt_type == 'general':
            tokens = torch.cat([
                clip.tokenize(f'a photo with {quality} quality')
                for quality in GENERAL_QUALITIES]).to(device)
            with torch.no_grad():
                features = self.model.encode_text(tokens).float()
            self.register_buffer('text_features', F.normalize(features, dim=-1))
        else:
            tokens = tokenize_joint_prompts(device)
            with torch.no_grad():
                features = self.model.encode_text(tokens).float()
            features = features.view(
                len(qualitys), len(artifacts), len(joint_templates), -1).mean(2)
            self.register_buffer('text_features', F.normalize(features, dim=-1))

    def freeze_backbone(self, last_n_blocks=3):
        _freeze_clip_backbone(self.model, last_n_blocks)

    def forward(self, x, coords=None):
        _validate_views(x, coords)
        batch_size, num_view = x.shape[:2]
        features = self.model.encode_image(
            x.reshape(-1, *x.shape[2:])).float()
        features = F.normalize(features, dim=-1)
        scale = self.model.logit_scale.exp().float()
        if self.prompt_type == 'general':
            view_logits = scale * features @ self.text_features.t()
            logits = view_logits.view(batch_size, num_view, -1).mean(1)
            quality_prob = F.softmax(logits, dim=-1)
            joint_logits = logits.unsqueeze(-1)
            joint_prob = quality_prob.unsqueeze(-1)
        else:
            view_logits = scale * torch.einsum(
                'bd,qad->bqa', features, self.text_features)
            joint_logits = view_logits.view(
                batch_size, num_view, len(qualitys), len(artifacts)).mean(1)
            joint_prob = F.softmax(joint_logits.flatten(1), dim=-1).view_as(
                joint_logits)
            quality_prob = joint_prob.sum(-1)
        levels = torch.linspace(
            0, 1, quality_prob.size(1), device=x.device,
            dtype=quality_prob.dtype)
        quality = torch.sum(quality_prob * levels.unsqueeze(0), dim=1)
        return {
            'quality': quality,
            'quality_prob': quality_prob,
            'joint_logits': joint_logits,
            'joint_prob': joint_prob,
        }


class GLHRAB1(nn.Module):
    """B1 plus a zero-initialized global/local heterogeneity residual."""

    def __init__(self, device, ckpt=None, clip_model=None, rank=8):
        super().__init__()
        if rank != 8:
            raise ValueError('GLHRA rank is preregistered as 8')
        state, is_full = _checkpoint_state(ckpt, device)
        self.model = _make_clip(device, state, is_full, clip_model)
        if state is not None:
            _load_backbone(self.model, state, is_full)
        self.device = torch.device(device)
        tokens = torch.cat([
            clip.tokenize(f'a photo with {quality} quality')
            for quality in GENERAL_QUALITIES]).to(device)
        with torch.no_grad():
            features = self.model.encode_text(tokens).float()
        self.register_buffer('text_features', F.normalize(features, dim=-1))
        feature_dim = self.model.visual.output_dim
        self.adapter_norm = nn.LayerNorm(feature_dim * 3)
        self.adapter_w1 = nn.Linear(feature_dim * 3, rank)
        self.adapter_w2 = nn.Linear(rank, 1)
        self.adapter_w2.weight.data.zero_()
        self.adapter_w2.bias.data.zero_()

    def freeze_backbone(self, last_n_blocks=3):
        _freeze_clip_backbone(self.model, last_n_blocks)
        for parameter in (list(self.adapter_norm.parameters())
                          + list(self.adapter_w1.parameters())
                          + list(self.adapter_w2.parameters())):
            parameter.requires_grad = True

    def forward(self, x, coords=None):
        _validate_views(x, coords)
        batch_size, views = x.shape[:2]
        features = self.model.encode_image(
            x.reshape(-1, *x.shape[2:])).float()
        features = F.normalize(features, dim=-1).view(batch_size, views, -1)
        scale = self.model.logit_scale.exp().float()
        view_logits = scale * features.reshape(-1, features.size(-1)) @ self.text_features.t()
        logits = view_logits.view(batch_size, views, -1).mean(1)
        quality_prob = F.softmax(logits, dim=-1)
        levels = torch.linspace(0, 1, quality_prob.size(1), device=x.device,
                                dtype=quality_prob.dtype)
        base_quality = torch.sum(quality_prob * levels.unsqueeze(0), dim=1)
        global_feature = features[:, 0]
        local_feature = features[:, 1:]
        local_mean = local_feature.mean(1)
        local_std = local_feature.std(1, unbiased=False)
        local_gap = global_feature - local_mean
        heterogeneity = torch.cat([local_mean, local_std, local_gap], dim=1)
        delta = self.adapter_w2(F.gelu(self.adapter_w1(
            self.adapter_norm(heterogeneity)))).squeeze(1)
        return {
            'quality': base_quality + delta,
            'base_quality': base_quality,
            'delta': delta,
            'quality_prob': quality_prob,
            'joint_logits': logits.unsqueeze(-1),
            'joint_prob': quality_prob.unsqueeze(-1),
            'global_feature': global_feature,
            'local_features': local_feature,
            'local_mean': local_mean,
            'local_std': local_std,
            'local_gap': local_gap,
            'heterogeneity': heterogeneity,
        }
