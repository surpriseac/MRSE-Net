import torch
from torch import nn



class FC3G(nn.Module):
    def __init__(self, in_channels, gap_length=1, ratio=6, dropout=0.5, out_dim=1):
        super().__init__()
        self.out_dim= out_dim
        in_channels = in_channels * gap_length
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        self.Lr1 = nn.Sequential(
            nn.AdaptiveAvgPool1d(gap_length),
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, out_dim),
        )
        print(f"FC3G Module: [inchannls:{in_channels}, gap_length:{gap_length}, ratio:{ratio}] {in_channels} -> {Lr1_out} -> {Lr2_out} -> {self.out_dim}")

    def forward(self, x):
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        return out


class FC3(nn.Module):
    def __init__(self, in_channels, ratio=6, dropout=0.5, out_dim=1):
        super().__init__()
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, out_dim),
        )
        print(f"FC3 Module: [inchannls:{in_channels}, ratio:{ratio}]{in_channels} -> {Lr1_out} -> {Lr2_out} -> {out_dim}")

    def forward(self, x):
        out = torch.flatten(x, 1)
        out = self.Lr1(out)
        out = self.Lr2(out)
        out = self.Lr3(out)
        return out


class FC4G(nn.Module):
    def __init__(self, in_channels, gap_length=1, ratio=8, dropout=0.5):
        super().__init__()
        in_channels = in_channels * gap_length
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        self.Lr1 = nn.Sequential(
            nn.AdaptiveAvgPool1d(gap_length),
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, 1),
        )
        print(f"FC4G Module: [inchannls:{in_channels}, gap_length:{gap_length} ratio:{ratio}] {in_channels} -> {Lr1_out} -> {Lr2_out} -> {Lr3_out} -> {1}")

    def forward(self, x):
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        return out


class FC4(nn.Module):
    def __init__(self, in_channels, ratio=8, dropout=0.5, out_dim=1):
        super().__init__()
        self.out_dim = out_dim
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.GELU(),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.GELU(),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, self.out_dim),
        )
        print(f"FC4 Module: [inchannls:{in_channels}, ratio:{ratio}] {in_channels} -> {Lr1_out} -> {Lr2_out} -> {Lr3_out} -> {self.out_dim}")

    def forward(self, x):
        out = torch.flatten(x, 1)
        out = self.Lr1(out)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        return out


class FC4_ReLU(nn.Module):
    def __init__(self, in_channels, ratio=8, dropout=0.5, out_dim=1):
        super().__init__()
        self.out_dim = out_dim
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, self.out_dim),
        )
        print(f"FC4 Module: [inchannls:{in_channels}, ratio:{ratio}] {in_channels} -> {Lr1_out} -> {Lr2_out} -> {Lr3_out} -> {self.out_dim}")

    def forward(self, x):
        out = torch.flatten(x, 1)
        out = self.Lr1(out)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        return out


class FC5G(nn.Module):
    def __init__(self, in_channels, ratio=8, gap_length=1, dropout=0.2):
        super().__init__()
        in_channels = in_channels * gap_length
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        self.Lr1 = nn.Sequential(
            nn.AdaptiveAvgPool1d(gap_length),
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, 1),
        )
        print(
            f"FC5G Module: [inchannls:{in_channels}, gap_length:{gap_length} ratio:{ratio}] {in_channels} -> {Lr1_out} -> {Lr2_out} -> {Lr3_out} -> {Lr4_out} -> {1}")

    def forward(self, x):
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        return out


class FC5(nn.Module):
    def __init__(self, in_channels, ratio=8, dropout=0.2):
        super().__init__()
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, 1),
        )
        # print(f"FC5 Module: [inchannls:{in_channels}, ratio:{ratio}]{in_channels} -> {Lr1_out} -> {Lr2_out} -> {Lr3_out} -> {Lr4_out} -> {1}")

    def forward(self, x):
        out = torch.flatten(x, 1)
        out = self.Lr1(out)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        return out


class FC6G(nn.Module):
    def __init__(self, in_channels, ratio=8, gap_length=1, dropout=0.2):
        super().__init__()
        in_channels = in_channels * gap_length
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        Lr5_out = Lr4_out // ratio
        self.Lr1 = nn.Sequential(
            nn.AdaptiveAvgPool1d(gap_length),
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, Lr5_out),
            nn.BatchNorm1d(Lr5_out),
            nn.ReLU(inplace=True),
        )
        self.Lr6 = nn.Sequential(
            nn.Linear(Lr5_out, 1),
        )
        print(
            f"FC7G Module: [inchannls:{in_channels}, gap_length:{gap_length} ratio:{ratio}] {in_channels} ->{Lr1_out} ->{Lr2_out} ->{Lr3_out} ->{Lr4_out} ->{Lr5_out} ->1 ")

    def forward(self, x):
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        out = self.Lr6(out)
        return out


class FC6(nn.Module):
    def __init__(self, in_channels, ratio=8, dropout=0.2):
        super().__init__()
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        Lr5_out = Lr4_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, Lr5_out),
            nn.BatchNorm1d(Lr5_out),
            nn.ReLU(inplace=True),
        )
        self.Lr6 = nn.Sequential(
            nn.Linear(Lr5_out, 1),
        )
        print(f"FC6 Module: [inchannls:{in_channels}, ratio:{ratio}] {in_channels} ->{Lr1_out} ->{Lr2_out} ->{Lr3_out} ->{Lr4_out} ->{Lr5_out} ->1 ")

    def forward(self, x):
        x = torch.flatten(x, 1)
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        out = self.Lr6(out)
        return out


class FC7G(nn.Module):
    def __init__(self, in_channels, ratio=8, gap_length=1, dropout=0.2):
        super().__init__()
        in_channels = in_channels * gap_length
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        Lr5_out = Lr4_out // ratio
        Lr6_out = Lr5_out // ratio
        self.Lr1 = nn.Sequential(
            nn.AdaptiveAvgPool1d(gap_length),
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, Lr5_out),
            nn.BatchNorm1d(Lr5_out),
            nn.ReLU(inplace=True),
        )
        self.Lr6 = nn.Sequential(
            nn.Linear(Lr5_out, Lr6_out),
            nn.BatchNorm1d(Lr6_out),
            nn.ReLU(inplace=True),
        )
        self.Lr7 = nn.Sequential(
            nn.Linear(Lr6_out, 1),
        )
        print(
            f"FC7G Module: [inchannls:{in_channels}, gap_length:{gap_length} ratio:{ratio}] {in_channels}->{Lr1_out}->{Lr2_out}->{Lr3_out}->{Lr4_out}->{Lr5_out}->{Lr6_out}->1")

    def forward(self, x):
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        out = self.Lr6(out)
        out = self.Lr7(out)
        return out


class FC7(nn.Module):
    def __init__(self, in_channels, ratio=8, dropout=0.2):
        super().__init__()
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        Lr5_out = Lr4_out // ratio
        Lr6_out = Lr5_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, Lr5_out),
            nn.BatchNorm1d(Lr5_out),
            nn.ReLU(inplace=True),
        )
        self.Lr6 = nn.Sequential(
            nn.Linear(Lr5_out, Lr6_out),
            nn.BatchNorm1d(Lr6_out),
            nn.ReLU(inplace=True),
        )
        self.Lr7 = nn.Sequential(
            nn.Linear(Lr6_out, 1),
        )
        print(f"FC7 Module: [inchannls:{in_channels}, ratio:{ratio}] {in_channels}->{Lr1_out}->{Lr2_out}->{Lr3_out}->{Lr4_out}->{Lr5_out}->{Lr6_out}->1")

    def forward(self, x):
        x = torch.flatten(x, 1)
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        out = self.Lr6(out)
        out = self.Lr7(out)
        return out


class FC8G(nn.Module):
    def __init__(self, in_channels, ratio=8, gap_length=1, dropout=0.2):
        super().__init__()
        in_channels = in_channels * gap_length
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        Lr5_out = Lr4_out // ratio
        Lr6_out = Lr5_out // ratio
        Lr7_out = Lr6_out // ratio
        self.Lr1 = nn.Sequential(
            nn.AdaptiveAvgPool1d(gap_length),
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, Lr5_out),
            nn.BatchNorm1d(Lr5_out),
            nn.ReLU(inplace=True),
        )
        self.Lr6 = nn.Sequential(
            nn.Linear(Lr5_out, Lr6_out),
            nn.BatchNorm1d(Lr6_out),
            nn.ReLU(inplace=True),
        )
        self.Lr7 = nn.Sequential(
            nn.Linear(Lr6_out, Lr7_out),
            nn.BatchNorm1d(Lr7_out),
            nn.ReLU(inplace=True),
        )
        self.Lr8 = nn.Sequential(
            nn.Linear(Lr7_out, 1),
        )
        print(
            f"FC8G Module: [inchannls:{in_channels}, gap_length:{gap_length} ratio:{ratio}] {in_channels}->{Lr1_out}->{Lr2_out}->{Lr3_out}->{Lr4_out}->{Lr5_out}->{Lr6_out}->{Lr7_out}->1")

    def forward(self, x):
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        out = self.Lr6(out)
        out = self.Lr7(out)
        out = self.Lr8(out)
        return out


class FC8(nn.Module):
    def __init__(self, in_channels, ratio=8, dropout=0.2):
        super().__init__()
        Lr1_out = in_channels // ratio
        Lr2_out = Lr1_out // ratio
        Lr3_out = Lr2_out // ratio
        Lr4_out = Lr3_out // ratio
        Lr5_out = Lr4_out // ratio
        Lr6_out = Lr5_out // ratio
        Lr7_out = Lr6_out // ratio
        self.Lr1 = nn.Sequential(
            nn.Linear(in_channels, Lr1_out),
            nn.BatchNorm1d(Lr1_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.Lr2 = nn.Sequential(
            nn.Linear(Lr1_out, Lr2_out),
            nn.BatchNorm1d(Lr2_out),
            nn.ReLU(inplace=True),
        )
        self.Lr3 = nn.Sequential(
            nn.Linear(Lr2_out, Lr3_out),
            nn.BatchNorm1d(Lr3_out),
            nn.ReLU(inplace=True),
        )
        self.Lr4 = nn.Sequential(
            nn.Linear(Lr3_out, Lr4_out),
            nn.BatchNorm1d(Lr4_out),
            nn.ReLU(inplace=True),
        )
        self.Lr5 = nn.Sequential(
            nn.Linear(Lr4_out, Lr5_out),
            nn.BatchNorm1d(Lr5_out),
            nn.ReLU(inplace=True),
        )
        self.Lr6 = nn.Sequential(
            nn.Linear(Lr5_out, Lr6_out),
            nn.BatchNorm1d(Lr6_out),
            nn.ReLU(inplace=True),
        )
        self.Lr7 = nn.Sequential(
            nn.Linear(Lr6_out, Lr7_out),
            nn.BatchNorm1d(Lr7_out),
            nn.ReLU(inplace=True),
        )
        self.Lr8 = nn.Sequential(
            nn.Linear(Lr7_out, 1),
        )
        print(f"FC8 Module: [inchannls:{in_channels}, ratio:{ratio}] {in_channels}->{Lr1_out}->{Lr2_out}->{Lr3_out}->{Lr4_out}->{Lr5_out}->{Lr6_out}->{Lr7_out}->1")

    def forward(self, x):
        x = torch.flatten(x, 1)
        out = self.Lr1(x)
        out = self.Lr2(out)
        out = self.Lr3(out)
        out = self.Lr4(out)
        out = self.Lr5(out)
        out = self.Lr6(out)
        out = self.Lr7(out)
        out = self.Lr8(out)
        return out
