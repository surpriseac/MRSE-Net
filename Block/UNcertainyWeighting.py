import math

import numpy
import torch
import torch.nn as nn


class UncertaintyLossWrapper(nn.Module):
    def __init__(self, num_tasks):
        super().__init__()
        self.sigma = nn.Parameter(torch.full((num_tasks,), 0.7, dtype=torch.float32))
        # self.sigma.data[0] = 0.65
        # self.sigma.data[1] = 0.55
        # self.sigma.data[2] = 0.75

    def get_var(self):
        # 1 / (2*sigma)
        lam = (0.5 / self.sigma ** 2).cpu().detach().numpy()
        return lam, [3.0 * l / lam.sum() for l in lam]

    def forward(self, losses):
        total_loss = 0
        for i, loss in enumerate(losses):
            total_loss += (0.5 / self.sigma[i] ** 2) * loss + 0.9 * torch.log(self.sigma[i])
        return total_loss
