import numpy
import torch
from torch import nn


class CrossStitch(nn.Module):
    def __init__(self, num_tasks):
        super().__init__()
        # 初始化为单位矩阵（初始时完全不共享）
        self.alpha = nn.Parameter(torch.eye(num_tasks))

    def get_alpha(self):
        return self.alpha.detach().cpu().numpy()

    def forward(self, features):
        """
        features: list of tensors, 每个任务一个 [B, C, H, W] 或 [B, C]
        """
        num_tasks = len(features)
        out = []
        for t in range(num_tasks):
            mix = 0
            for j in range(num_tasks):
                mix = mix + self.alpha[t, j] * features[j]
            out.append(mix)
        return out