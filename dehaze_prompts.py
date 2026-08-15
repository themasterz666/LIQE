import clip
import torch


qualitys = ['bad', 'poor', 'fair', 'good', 'excellent']

artifacts = [
    'natural appearance and clear visibility',
    'residual haze and low visibility',
    'spatially uneven residual haze',
    'halo or ringing artifacts near edges',
    'an unnatural color cast',
    'over-enhancement and excessive contrast',
    'over-smoothing and loss of fine details',
]

joint_templates = [
    'a dehazed photo with {artifact}, which is of {quality} quality',
    'a restored haze-free image showing {artifact} and {quality} quality',
]

artifact_templates = [
    'a dehazed photo with {artifact}',
    'a restored image showing {artifact}',
]


def joint_prompt_records():
    """Return prompts in the exact [quality, artifact, template] tensor order."""
    return [
        {
            'quality_index': quality_index,
            'quality': quality,
            'artifact_index': artifact_index,
            'artifact': artifact,
            'template_index': template_index,
            'template': template,
            'text': template.format(quality=quality, artifact=artifact),
        }
        for quality_index, quality in enumerate(qualitys)
        for artifact_index, artifact in enumerate(artifacts)
        for template_index, template in enumerate(joint_templates)
    ]


def artifact_prompt_records():
    """Return artifact prompts in exact [artifact, template] tensor order."""
    return [
        {
            'artifact_index': artifact_index,
            'artifact': artifact,
            'template_index': template_index,
            'template': template,
            'text': template.format(artifact=artifact),
        }
        for artifact_index, artifact in enumerate(artifacts)
        for template_index, template in enumerate(artifact_templates)
    ]


def get_prompt_metadata():
    return {
        'quality_levels': list(qualitys),
        'artifacts': list(artifacts),
        'joint_tensor_order': ['quality', 'artifact', 'template'],
        'artifact_tensor_order': ['artifact', 'template'],
        'joint_prompts': joint_prompt_records(),
        'artifact_prompts': artifact_prompt_records(),
    }


def tokenize_joint_prompts(device):
    texts = [clip.tokenize(record['text']) for record in joint_prompt_records()]
    return torch.cat(texts).to(device)


def tokenize_artifact_prompts(device):
    texts = [clip.tokenize(record['text']) for record in artifact_prompt_records()]
    return torch.cat(texts).to(device)
