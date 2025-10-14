import torch
from torch import nn

from Block.SoftMaxGate import SoftMaxGate


class GroupMultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_list, res_connection=True):
        super().__init__()
        assert in_channels % len(kernel_list) == 0, \
            f"私有报错 输入通道为:{in_channels}, 核数目是:{len(kernel_list)}, 无法整除"
        self.num_groups = len(kernel_list)
        self.res_connection = res_connection
        layer = []
        for k in kernel_list:
            layer.append(
                nn.Conv1d(
                    in_channels=in_channels//self.num_groups,
                    out_channels=out_channels//self.num_groups,
                    kernel_size=k,
                    stride=1,
                    padding=(k-1)//2
                )
            )
        self.MSC = nn.ModuleList(layer)
        self.Gate = SoftMaxGate(in_channels, 4, mlp_gate=4)
        self.ResConv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.CONV = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        x_chunks = torch.chunk(x, chunks=self.num_groups, dim=1)
        y_chunks = [conv(xc) for conv, xc in zip(self.MSC, x_chunks)]
        weights = self.Gate(x)
        y_weighted = [y_chunks[i]*weights[:, i].unsqueeze(-1).unsqueeze(-1) for i in range(self.num_groups)]
        out = torch.cat(y_weighted, dim=1)
        if self.res_connection:
            out = self.CONV(out) + self.ResConv(x)
        else:
            out = self.CONV(out)
        return out















