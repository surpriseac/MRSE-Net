import numpy
import torch
from torch import nn


class SoftMaxGate(nn.Module):
    def __init__(self, in_channels, num_branches, mlp_gate):
        super().__init__()
        self.num_branches = num_branches
        self.gate_mlp = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // mlp_gate),
            nn.Sigmoid(),
            nn.Linear(in_channels // mlp_gate, num_branches),
            nn.Softmax(dim=-1)
        )
        self.gatew = numpy.array([1] * num_branches)

    def forward(self, x):
        logits = self.gate_mlp(x)
        self.gatew = torch.mean(logits, dim=0).detach().cpu().numpy()
        return logits
