"""Same-content pairwise ranking objective and diagnostics."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentPairRankingLoss(nn.Module):
    def __init__(self, temperature=0.10, min_gap=0.05):
        super().__init__()
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        self.temperature = float(temperature)
        self.min_gap = float(min_gap)

    def forward(self, prediction, mos, content_ids):
        prediction = prediction.reshape(-1)
        mos = mos.reshape(-1).to(device=prediction.device, dtype=prediction.dtype)
        if prediction.numel() != mos.numel() or len(content_ids) != len(mos):
            raise ValueError('prediction, MOS, and content IDs must align')
        upper = torch.triu(
            torch.ones(len(mos), len(mos), dtype=torch.bool,
                       device=prediction.device), diagonal=1)
        same_content = torch.tensor(
            [[str(left) == str(right) for right in content_ids]
             for left in content_ids],
            dtype=torch.bool, device=prediction.device)
        gap_matrix = (mos[:, None] - mos[None, :]).abs()
        mask = upper & same_content & (gap_matrix >= self.min_gap)
        left, right = mask.nonzero(as_tuple=True)
        if left.numel() == 0:
            zero = prediction.sum() * 0.0
            return zero, {
                'valid_pair_count': 0,
                'correct_pair_count': 0,
                'rank_accuracy': 0.0,
                'gaps': prediction.new_empty(0),
                'pair_indices': torch.empty(
                    (0, 2), dtype=torch.long, device=prediction.device),
            }
        delta_prediction = prediction[left] - prediction[right]
        target = (mos[left] > mos[right]).to(prediction.dtype)
        logits = delta_prediction / self.temperature
        loss = F.binary_cross_entropy_with_logits(logits, target)
        predicted_target = logits >= 0
        correct = (predicted_target == target.bool()).sum()
        return loss, {
            'valid_pair_count': int(left.numel()),
            'correct_pair_count': int(correct.item()),
            'rank_accuracy': float(correct.item() / left.numel()),
            'gaps': gap_matrix[left, right].detach(),
            'pair_indices': torch.stack([left, right], dim=1).detach(),
        }
