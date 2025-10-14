import torch
from torch import nn

from Block.SoftMaxGate import SoftMaxGate


class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_list):
        super().__init__()
        layer = []
        for k in kernel_list:
            layer.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=k,
                        stride=1,
                        padding=(k - 1) // 2
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        self.MSC = nn.ModuleList(layer)
        self.Gate = SoftMaxGate(in_channels, len(kernel_list), mlp_gate=4)

    def forward(self, x):
        x_list = torch.stack([conv(x) for conv in self.MSC], dim=1)
        weights = self.Gate(x).unsqueeze(-1).unsqueeze(-1)
        return torch.sum(x_list * weights, dim=1)


