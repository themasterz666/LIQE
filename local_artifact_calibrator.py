import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptInitializedCosineCalibrator(nn.Module):
    def __init__(self, text_prototypes, init_temperature=10.0):
        super().__init__()
        if text_prototypes.ndim != 2 or text_prototypes.size(0) != 7:
            raise ValueError('text_prototypes must have shape [7,D]')
        self.prototypes = nn.Parameter(text_prototypes.detach().clone())
        self.bias = nn.Parameter(torch.zeros(7, device=text_prototypes.device))
        self.log_temperature = nn.Parameter(torch.tensor(
            math.log(init_temperature), device=text_prototypes.device))

    def forward(self, features):
        features = F.normalize(features, dim=-1)
        prototypes = F.normalize(self.prototypes, dim=-1)
        temperature = self.log_temperature.exp().clamp(1.0, 30.0)
        return temperature * features @ prototypes.t() + self.bias

    def temperature(self):
        return self.log_temperature.exp().clamp(1.0, 30.0)
