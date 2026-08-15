import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibratedDQALoss(nn.Module):
    def __init__(self, ce_weight=0.02, stats_weight=1e-3):
        super(CalibratedDQALoss, self).__init__()
        self.ce_weight = ce_weight
        self.stats_weight = stats_weight

    def forward(self, clean_output, target, hetero_output=None,
                artifact_label=None, use_stats=False):
        huber = F.smooth_l1_loss(clean_output['quality'], target)
        ce = target.new_zeros(())
        if hetero_output is not None:
            if artifact_label is None:
                raise ValueError('artifact_label is required with hetero_output')
            ce = F.cross_entropy(
                hetero_output['calibrated_artifact_logits'].flatten(0, 1),
                artifact_label.flatten())
        stats = target.new_zeros(())
        if use_stats:
            coefficients = clean_output['stats_coefficients']
            stats = torch.sum(coefficients ** 2)
        total = huber + self.ce_weight * ce + self.stats_weight * stats
        return total, {
            'total': total.detach(),
            'huber': huber.detach(),
            'ce': ce.detach(),
            'stats_reg': stats.detach(),
        }
