from torch import nn


class SE_Conv(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.conv_fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # [B, C, 1]
            nn.Conv1d(channels, max(4, channels // reduction), 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(max(4, channels // reduction), channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.conv_fc(x)
