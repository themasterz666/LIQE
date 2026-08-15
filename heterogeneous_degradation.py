import random

import torch
import torch.nn.functional as F


def _blur(x, kernel_size):
    padding = kernel_size // 2
    x = F.pad(x.unsqueeze(0), (padding,) * 4, mode='reflect')
    return F.avg_pool2d(x, kernel_size, stride=1, padding=0).squeeze(0)


def _validate_patches(x):
    if x.ndim not in (3, 4):
        raise ValueError('Expected [3,H,W] or [R,3,H,W] unnormalized patches')
    channel_dim = 0 if x.ndim == 3 else 1
    if x.size(channel_dim) != 3:
        raise ValueError('Heterogeneous degradation requires RGB tensors')
    if not x.is_floating_point():
        raise TypeError('Heterogeneous degradation requires floating tensors')
    if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError('Heterogeneous degradation expects values in [0,1]')
    if min(x.shape[-2:]) <= 4:
        raise ValueError('Patches must be larger than the reflection padding')


def residual_haze(x, severity):
    airlight = x.new_tensor([0.85, 0.90, 0.95]).view(3, 1, 1)
    alpha = 0.08 + 0.22 * severity
    return torch.clamp((1.0 - alpha) * x + alpha * airlight, 0, 1)


def uneven_haze(x, severity, reverse=None):
    height, width = x.shape[-2:]
    axis = torch.linspace(0, 1, width, device=x.device).view(1, 1, width)
    if reverse is None:
        reverse = random.random() < 0.5
    if reverse:
        axis = axis.flip(-1)
    alpha = (0.04 + 0.26 * severity * axis).expand(1, height, width)
    airlight = x.new_tensor([0.88, 0.91, 0.96]).view(3, 1, 1)
    return torch.clamp((1.0 - alpha) * x + alpha * airlight, 0, 1)


def halo_ringing(x, severity):
    low = _blur(x, 5)
    strength = 0.5 + 1.5 * severity
    return torch.clamp(x + strength * (x - low), 0, 1)


def color_cast(x, severity, preset=None):
    presets = [
        [1.0, 0.92, 0.82], [0.84, 0.94, 1.0], [0.92, 1.0, 0.86]]
    if preset is None:
        preset = random.randrange(len(presets))
    gains = presets[int(preset) % len(presets)]
    gains = x.new_tensor(gains).view(3, 1, 1)
    gains = 1.0 + severity * (gains - 1.0)
    return torch.clamp(x * gains, 0, 1)


def over_enhance(x, severity):
    mean = x.mean(dim=(-2, -1), keepdim=True)
    contrast = 1.15 + 0.55 * severity
    sharp = x + (0.3 + severity) * (x - _blur(x, 3))
    return torch.clamp((sharp - mean) * contrast + mean, 0, 1)


def over_smooth(x, severity):
    kernel_size = 3 if severity < 0.5 else 5
    smooth = _blur(x, kernel_size)
    alpha = 0.4 + 0.5 * severity
    return torch.clamp((1.0 - alpha) * x + alpha * smooth, 0, 1)


operations = [
    lambda x, severity: x,
    residual_haze,
    uneven_haze,
    halo_ringing,
    color_cast,
    over_enhance,
    over_smooth,
]


def apply_fixed_artifact(x, label, severity, direction='none'):
    """Apply one reproducibly specified synthetic artifact to an RGB patch.

    ``direction`` is meaningful for uneven haze and color cast.  The regular
    training augmentation remains random and continues to use
    :func:`heterogeneous_degrade`; this helper is solely for the frozen
    calibration holdout manifest.
    """
    label = int(label)
    if label == 0:
        return x
    if label == 1:
        return residual_haze(x, severity)
    if label == 2:
        return uneven_haze(x, severity, reverse=direction == 'right_to_left')
    if label == 3:
        return halo_ringing(x, severity)
    if label == 4:
        preset = int(str(direction).replace('color_preset_', '') or 0)
        return color_cast(x, severity, preset=preset)
    if label == 5:
        return over_enhance(x, severity)
    if label == 6:
        return over_smooth(x, severity)
    raise ValueError(f'Unknown artifact label: {label}')


def heterogeneous_degrade(local_patches):
    _validate_patches(local_patches)
    if local_patches.ndim != 4:
        raise ValueError('Expected local_patches with shape [R,3,H,W]')
    labels = torch.randint(
        0, len(operations), (local_patches.size(0),),
        device=local_patches.device, dtype=torch.long)
    if labels.unique().numel() == 1 and labels.numel() > 1:
        labels[-1] = (labels[-1] + 1) % len(operations)
    output = []
    for patch, label in zip(local_patches, labels):
        severity = random.uniform(0.25, 1.0)
        output.append(operations[label.item()](patch, severity))
    return torch.stack(output), labels.long()
