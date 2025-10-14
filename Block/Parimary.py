from torch import nn


class Primary(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.Sigmoid(),
            nn.Conv1d(32, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.in_conv(x)
