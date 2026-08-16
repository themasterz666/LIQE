import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from HeteroLIQE import (
    _checkpoint_state, _freeze_clip_backbone, _load_backbone, _make_clip,
    _report_load, _validate_views,
)
from dehaze_prompts import (
    artifacts, artifact_templates, joint_templates, qualitys,
    tokenize_artifact_prompts, tokenize_joint_prompts,
)
from local_artifact_calibrator import PromptInitializedCosineCalibrator


ARTIFACT_SEVERITY = (0.00, 0.85, 1.00, 0.75, 0.60, 0.65, 0.60)


def coordinate_adjacency(coords):
    """Return grid-adjacent pairs derived only from geometry, not crop order."""
    if coords.ndim != 3 or coords.size(-1) != 2:
        raise ValueError('coords must have shape [B,R,2]')
    regions = coords.size(1)
    grid = int(round(math.sqrt(regions)))
    if grid * grid != regions:
        raise ValueError(f'Expected square grid region count, got {regions}')
    edge_count = 2 * grid * (grid - 1)
    pairs = torch.triu_indices(regions, regions, offset=1, device=coords.device)
    distances = torch.cdist(coords, coords, p=2)
    values = distances[:, pairs[0], pairs[1]]
    selected = values.topk(edge_count, largest=False).indices
    return torch.stack(
        [pairs[0][selected], pairs[1][selected]], dim=1)


class CalibratedLIQE(nn.Module):
    """A1 base with local artifact calibration and zero-init spatial statistics."""

    def __init__(self, device, ckpt=None, use_spatial_stats=False,
                 clip_model=None):
        super(CalibratedLIQE, self).__init__()
        state, is_full = _checkpoint_state(ckpt, device)
        self.model = _make_clip(device, state, is_full, clip_model)
        if state is not None:
            _load_backbone(self.model, state, is_full)
        self.device = torch.device(device)
        feature_dim = self.model.visual.output_dim

        joint_tokens = tokenize_joint_prompts(device)
        artifact_tokens = tokenize_artifact_prompts(device)
        with torch.no_grad():
            joint = self.model.encode_text(joint_tokens).float()
            artifact = self.model.encode_text(artifact_tokens).float()
        joint = joint.view(
            len(qualitys), len(artifacts), len(joint_templates), -1).mean(2)
        artifact = artifact.view(
            len(artifacts), len(artifact_templates), -1).mean(1)
        self.register_buffer('joint_text_features', F.normalize(joint, dim=-1))
        self.register_buffer(
            'artifact_text_features', F.normalize(artifact, dim=-1))
        self.register_buffer(
            'artifact_severity',
            torch.tensor(ARTIFACT_SEVERITY, dtype=torch.float32))

        self.artifact_delta = nn.Linear(feature_dim, len(artifacts))
        self.artifact_delta.weight.data.zero_()
        self.artifact_delta.bias.data.zero_()
        self.alpha_mu = nn.Parameter(torch.zeros(()))
        self.alpha_sigma = nn.Parameter(torch.zeros(()))
        self.alpha_edge = nn.Parameter(torch.zeros(()))
        self.use_spatial_stats = bool(use_spatial_stats)

        if is_full:
            incompatible = self.load_state_dict(state, strict=False)
            matched = len(self.state_dict()) - len(incompatible.missing_keys)
            _report_load('CalibratedLIQE checkpoint', incompatible,
                         len(self.state_dict()), matched)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError('Full CalibratedLIQE checkpoint must match exactly')

    def freeze_for_c0(self):
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        for parameter in self.artifact_delta.parameters():
            parameter.requires_grad = True
        for parameter in (self.alpha_mu, self.alpha_sigma, self.alpha_edge):
            parameter.requires_grad = False

    def freeze_for_dqa(self, use_spatial_stats):
        _freeze_clip_backbone(self.model, last_n_blocks=3)
        for parameter in self.artifact_delta.parameters():
            parameter.requires_grad = True
        for parameter in (self.alpha_mu, self.alpha_sigma, self.alpha_edge):
            parameter.requires_grad = bool(use_spatial_stats)
        self.use_spatial_stats = bool(use_spatial_stats)

    def local_artifact_outputs(self, local_views):
        if local_views.ndim != 5 or local_views.size(2) != 3:
            raise ValueError('local_views must have shape [B,R,3,224,224]')
        batch, regions = local_views.shape[:2]
        feature = self.model.encode_image(
            local_views.reshape(-1, *local_views.shape[2:])).float()
        feature = F.normalize(feature, dim=-1).view(batch, regions, -1)
        scale = self.model.logit_scale.exp().float()
        raw = scale * feature @ self.artifact_text_features.t()
        calibrated = raw + self.artifact_delta(feature)
        return feature, raw, calibrated, F.softmax(calibrated, dim=-1)

    def forward(self, x, coords):
        _validate_views(x, coords)
        batch, views = x.shape[:2]
        feature = self.model.encode_image(
            x.reshape(-1, *x.shape[2:])).float()
        feature = F.normalize(feature, dim=-1)
        scale = self.model.logit_scale.exp().float()
        view_logits = scale * torch.einsum(
            'bd,qad->bqa', feature, self.joint_text_features)
        base_joint_logits = view_logits.view(
            batch, views, len(qualitys), len(artifacts)).mean(1)
        base_prob = F.softmax(base_joint_logits.flatten(1), dim=1).view_as(
            base_joint_logits)
        quality_levels = torch.linspace(
            0, 1, len(qualitys), device=x.device, dtype=base_prob.dtype)
        base_quality = torch.sum(
            base_prob.sum(-1) * quality_levels.unsqueeze(0), dim=1)

        local_feature = feature.view(batch, views, -1)[:, 1:]
        local_coords = coords[:, 1:].to(
            device=local_feature.device, dtype=local_feature.dtype)
        raw = scale * local_feature @ self.artifact_text_features.t()
        calibrated = raw + self.artifact_delta(local_feature)
        artifact_prob = F.softmax(calibrated, dim=-1)
        severity = self.artifact_severity.to(
            device=artifact_prob.device, dtype=artifact_prob.dtype)
        risk = torch.sum(artifact_prob * severity, dim=-1)
        mu = risk.mean(1)
        sigma = torch.sqrt(((risk - mu.unsqueeze(1)) ** 2).mean(1) + 1e-6)
        pair = coordinate_adjacency(local_coords)
        edge = (risk.gather(1, pair[:, 0]) -
                risk.gather(1, pair[:, 1])).abs().mean(1)
        coefficients = torch.stack(
            [torch.tanh(self.alpha_mu), torch.tanh(self.alpha_sigma),
             torch.tanh(self.alpha_edge)])
        delta_quality = 0.10 * (
            coefficients[0] * mu + coefficients[1] * sigma
            + coefficients[2] * edge)
        quality = base_quality + delta_quality if self.use_spatial_stats else base_quality
        return {
            'base_quality': base_quality,
            'quality': quality,
            'base_joint_logits': base_joint_logits,
            'local_artifact_logits': raw,
            'calibrated_artifact_logits': calibrated,
            'artifact_prob': artifact_prob,
            'mu': mu,
            'sigma': sigma,
            'edge': edge,
            'delta_quality': delta_quality,
            'stats_coefficients': coefficients,
        }


class C0BGuidedLIQE(CalibratedLIQE):
    """A1-exact quality branch with a C0B cosine artifact calibrator."""

    def __init__(self, device, liqe_ckpt, c0b_ckpt, use_spatial_stats=False,
                 clip_model=None):
        super().__init__(
            device, liqe_ckpt, use_spatial_stats=use_spatial_stats,
            clip_model=clip_model)
        del self.artifact_delta
        self.artifact_calibrator = PromptInitializedCosineCalibrator(
            self.artifact_text_features)
        checkpoint = torch.load(c0b_ckpt, map_location='cpu', weights_only=False)
        state = checkpoint.get('model_state_dict')
        if not isinstance(state, dict):
            raise ValueError('C0B checkpoint has no model_state_dict')
        incompatible = self.artifact_calibrator.load_state_dict(
            state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                'C0B calibrator checkpoint mismatch: '
                f'missing={incompatible.missing_keys}, '
                f'unexpected={incompatible.unexpected_keys}')
        self.c0b_checkpoint_epoch = int(checkpoint.get('epoch', -1))

    def freeze_for_dqa(self, use_spatial_stats):
        _freeze_clip_backbone(self.model, last_n_blocks=3)
        for parameter in self.artifact_calibrator.parameters():
            parameter.requires_grad = True
        for parameter in (self.alpha_mu, self.alpha_sigma, self.alpha_edge):
            parameter.requires_grad = bool(use_spatial_stats)
        self.use_spatial_stats = bool(use_spatial_stats)

    def local_artifact_outputs(self, local_views):
        if local_views.ndim != 5 or local_views.size(2) != 3:
            raise ValueError('local_views must have shape [B,R,3,224,224]')
        batch, regions = local_views.shape[:2]
        feature = self.model.encode_image(
            local_views.reshape(-1, *local_views.shape[2:])).float()
        feature = F.normalize(feature, dim=-1).view(batch, regions, -1)
        scale = self.model.logit_scale.exp().float()
        raw = scale * feature @ self.artifact_text_features.t()
        calibrated = self.artifact_calibrator(feature)
        return feature, raw, calibrated, F.softmax(calibrated, dim=-1)

    def forward(self, x, coords):
        _validate_views(x, coords)
        batch, views = x.shape[:2]
        feature = self.model.encode_image(
            x.reshape(-1, *x.shape[2:])).float()
        feature = F.normalize(feature, dim=-1)
        scale = self.model.logit_scale.exp().float()
        view_logits = scale * torch.einsum(
            'bd,qad->bqa', feature, self.joint_text_features)
        base_joint_logits = view_logits.view(
            batch, views, len(qualitys), len(artifacts)).mean(1)
        base_prob = F.softmax(base_joint_logits.flatten(1), dim=1).view_as(
            base_joint_logits)
        quality_levels = torch.linspace(
            0, 1, len(qualitys), device=x.device, dtype=base_prob.dtype)
        base_quality = torch.sum(
            base_prob.sum(-1) * quality_levels.unsqueeze(0), dim=1)

        local_feature = feature.view(batch, views, -1)[:, 1:]
        local_coords = coords[:, 1:].to(
            device=local_feature.device, dtype=local_feature.dtype)
        calibrated = self.artifact_calibrator(local_feature)
        artifact_prob = F.softmax(calibrated, dim=-1)
        severity = self.artifact_severity.to(
            device=artifact_prob.device, dtype=artifact_prob.dtype)
        risk = torch.sum(artifact_prob * severity, dim=-1)
        mu = risk.mean(1)
        sigma = torch.sqrt(((risk - mu.unsqueeze(1)) ** 2).mean(1) + 1e-6)
        pair = coordinate_adjacency(local_coords)
        edge = (risk.gather(1, pair[:, 0]) -
                risk.gather(1, pair[:, 1])).abs().mean(1)
        coefficients = torch.stack([
            torch.tanh(self.alpha_mu), torch.tanh(self.alpha_sigma),
            torch.tanh(self.alpha_edge)])
        delta_quality = 0.10 * (
            coefficients[0] * mu + coefficients[1] * sigma +
            coefficients[2] * edge)
        quality = (
            base_quality + delta_quality
            if self.use_spatial_stats else base_quality)
        return {
            'base_quality': base_quality,
            'quality': quality,
            'base_joint_logits': base_joint_logits,
            'calibrated_artifact_logits': calibrated,
            'artifact_prob': artifact_prob,
            'mu': mu,
            'sigma': sigma,
            'edge': edge,
            'delta_quality': delta_quality,
            'stats_coefficients': coefficients,
        }
