import time

import numpy
import torch
from torch import nn
from Block.ECA import ECAAttention
from Block.FC import *
from Block.Parimary import Primary
from Block.SE import SE_Conv
from Train.DataManager import DataManager
from Train.SingleWork import Working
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
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=in_channels // self.num_groups,
                        out_channels=out_channels // self.num_groups,
                        kernel_size=k,
                        stride=1,
                        padding=(k - 1) // 2
                    ),
                    ECAAttention(out_channels // self.num_groups)
                )
            )
        self.MSC = nn.ModuleList(layer)
        self.Gate = SoftMaxGate(in_channels, 4, mlp_gate=4)
        self.ResConv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.CONV = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x_chunks = torch.chunk(x, chunks=self.num_groups, dim=1)
        y_chunks = [conv(xc) for conv, xc in zip(self.MSC, x_chunks)]
        weights = self.Gate(x)
        y_weighted = [y_chunks[i] * weights[:, i].unsqueeze(-1).unsqueeze(-1) for i in range(self.num_groups)]
        out = torch.cat(y_weighted, dim=1)
        if self.res_connection:
            out = self.CONV(out) + self.ResConv(x)
        else:
            out = self.CONV(out)
        return out


class MainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.PMY = Primary()
        self.TA = GroupMultiScaleConv(32, out_channels=64, kernel_list=[3, 5, 7, 9])
        self.TB = GroupMultiScaleConv(64, out_channels=128, kernel_list=[3, 5, 7, 9])
        self.SE1 = SE_Conv(64, reduction=8)
        self.SE2 = SE_Conv(128, reduction=8)
        self.maxpool = nn.MaxPool1d(2, 2)
        self.FC = FC4_ReLU(in_channels=128 * 32, ratio=8, dropout=0.35, out_dim=1)

    def get_shared_parameters(self):
        return list(self.TB.parameters()) + list(self.SE2.parameters())

    def getW(self):
        return numpy.array([
            self.TA.Gate.gatew,
            self.TB.Gate.gatew,
        ])

    def forward(self, x):
        x_in = self.PMY(x)
        XT = self.TA(x_in)
        XT = self.SE1(XT)
        XT = self.maxpool(XT)
        XT = self.TB(XT)
        XT = self.SE2(XT)
        XT = self.maxpool(XT)
        out = self.FC(XT)
        return out


best15 = ['MultiECA_L2_215', 'MultiECA_L2_150', 'MultiECA_L2_25', 'MultiECA_L2_180', 'MultiECA_L2_255']
if __name__ == '__main__':
    time.sleep(70*60)
    DMR = DataManager(isICRAF=False, target=0, drop_rate=5)
    for seed in [5, 10, 15, 20, 25]:
        configures = {
            "parent": "测试梯度/0820单任务/LUCAS_Clay",
            'seed': seed,
            "version": f"Seed_{seed}",
            "tags": DMR.SSL,
            "id": 0,
            "epochs": 500,
            "lr": 0.00185,
            "batch_size": 386
        }
        Work = Working(configures=configures)
        Work.KMeanKFold(
            pattern=MainNet(),
            Features=DMR.AX,
            Targets=DMR.AY,
            Sign=DMR.Sign
        )
