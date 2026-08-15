import torch
import torch.nn as nn
import torch.nn.functional as F


class PairwiseRankingLoss(nn.Module):
    def __init__(self, margin=0.05, min_delta=0.05):
        super(PairwiseRankingLoss, self).__init__()
        self.margin = margin
        self.min_delta = min_delta

    def forward(self, pred, target):
        if pred.ndim != 1 or target.ndim != 1 or pred.shape != target.shape:
            raise ValueError('pred and target must be matching one-dimensional tensors')
        target_delta = target.unsqueeze(1) - target.unsqueeze(0)
        pred_delta = pred.unsqueeze(1) - pred.unsqueeze(0)
        upper = torch.triu(torch.ones_like(target_delta, dtype=torch.bool), 1)
        mask = upper & (target_delta.abs() >= self.min_delta)
        if not mask.any():
            return pred.new_zeros(())
        direction = target_delta.sign()
        loss = F.relu(self.margin - direction * pred_delta)
        return loss[mask].mean()


class HeteroDQALoss(nn.Module):
    def __init__(self, rank_weight=0.15, local_weight=0.25,
                 relation_weight=0.10):
        super(HeteroDQALoss, self).__init__()
        self.rank_loss = PairwiseRankingLoss()
        self.rank_weight = rank_weight
        self.local_weight = local_weight
        self.relation_weight = relation_weight

    def forward(self, clean_output, target, hetero_output=None,
                artifact_label=None, teacher_affinity=None):
        mos_loss = F.smooth_l1_loss(clean_output['quality'], target)
        rank_loss = self.rank_loss(clean_output['quality'], target)

        local_loss = target.new_tensor(0.0)
        relation_loss = target.new_tensor(0.0)
        if hetero_output is not None and artifact_label is not None:
            local_loss = F.cross_entropy(
                hetero_output['local_artifact_logits'].flatten(0, 1),
                artifact_label.flatten())
        if hetero_output is not None and teacher_affinity is not None:
            if hetero_output['region_affinity'].shape != teacher_affinity.shape:
                raise ValueError(
                    'student region_affinity and teacher_affinity shapes differ: '
                    f"{tuple(hetero_output['region_affinity'].shape)} != "
                    f'{tuple(teacher_affinity.shape)}')
            relation_loss = F.smooth_l1_loss(
                hetero_output['region_affinity'], teacher_affinity.detach())

        total_loss = mos_loss + self.rank_weight * rank_loss
        total_loss = total_loss + self.local_weight * local_loss
        total_loss = total_loss + self.relation_weight * relation_loss
        loss_dict = {
            'total': total_loss.detach(),
            'mos': mos_loss.detach(),
            'rank': rank_loss.detach(),
            'local': local_loss.detach(),
            'relation': relation_loss.detach(),
        }
        return total_loss, loss_dict
