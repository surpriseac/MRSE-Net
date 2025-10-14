from pathlib import Path
import numpy
import pandas
from scipy import signal
from scipy.spatial.distance import mahalanobis


class DataManager:
    prj_path = Path(__file__).resolve().parent.parent
    AX = None
    AY = None
    AYS = None
    Sign = None
    SSL = None

    def __init__(self, isICRAF=True, target=None, final_dims=128, drop_rate=3):
        if isICRAF:
            self.ICRAF(target=target)
        else:
            self.LUCAS(target=target)
        self.SG(19, 2)
        self.PAA(final_dims=final_dims)
        indices = self.Mahalanobis(X=self.AX, drop_rate=drop_rate)
        if target is not None:
            self.AX = self.AX[indices]
            self.AY = self.AY[indices]
            self.Sign = self.Sign[indices]
            print(f"Multi Load X{self.AX.shape} Y{self.AY.shape} Sign{self.Sign.shape} Completed From Dataset:{self.SSL}")
        else:
            self.AX = self.AX[indices]
            self.AYS = self.AYS[indices]
            self.Sign = self.Sign[indices]
            print(f"Multi Load X{self.AX.shape} YS{self.AYS.shape} Sign{self.Sign.shape} Completed From Dataset:{self.SSL}")


    targets_name = ["clay", "silt", "sand"]

    def ICRAF(self, target=None):
        self.SSL = "ICRAF模型-M"
        file_name = self.prj_path / "Sources" / "ICRAF_P1075_V3_C.csv"
        wave_length = [f"scan_visnir.{i}_ref" for i in range(400, 2450, 2)]
        DP = pandas.read_csv(file_name, header=0)
        DP = self.ClosureDrop(DP)
        self.AX = DP[wave_length].values
        self.AYS = DP[self.targets_name].values
        self.Sign = DP["soil_cluster"].values
        if target is not None:
            self.AY = DP[self.targets_name[target]].values

    def LUCAS(self, target=None):
        self.SSL = "LUCAS"
        file_name = self.prj_path / "Sources" / "LUCAS_P1050_V3_C.csv"
        wave_length = [f"spc.{i:g}" for i in numpy.arange(400, 2500, step=2)]
        DP = pandas.read_csv(file_name, header=0)
        DP = self.ClosureDrop(DP)
        self.AX = DP[wave_length].values
        self.AYS = DP[self.targets_name].values
        self.Sign = DP["soil_cluster"].values
        if target is not None:
            self.AY = DP[self.targets_name[target]].values

    def ClosureDrop(self, DP):
        TS = DP[self.targets_name].values
        count_sum = TS.shape[0]
        row_sums = TS.sum(axis=1)
        mask = (row_sums >= 99) & (row_sums < 101)
        print(f"剔除结构型总和不在[99,101]范围内的样本:{count_sum - numpy.sum(mask)}个,占{100 * (count_sum - numpy.sum(mask)) / count_sum:.3f}%")
        return DP[mask]

    @staticmethod
    def Mahalanobis(X, drop_rate):
        mean_vec = numpy.mean(X, axis=0)
        cov = numpy.cov(X, rowvar=False)
        inv_cov = numpy.linalg.inv(cov)
        distances = numpy.array([mahalanobis(x, mean_vec, inv_cov) for x in X])
        threshold = numpy.percentile(distances, 100 - drop_rate)
        mask = distances < threshold
        indices = numpy.where(mask)[0]
        print(f"Mahalanobis Completed [drop_rate:{drop_rate}%,drop_num:{X.shape[0] - len(indices)}/{X.shape[0]}]")
        return indices

    def SG(self, window_length=42, polyorder=2):
        print(f"SG Completed [window_length:{window_length},polyorder:{polyorder}]")
        self.AX = numpy.apply_along_axis(
            lambda row: signal.savgol_filter(row, window_length, polyorder, deriv=0),
            axis=1,
            arr=self.AX
        )

    def PAA(self, final_dims=128):
        print(f"PAA Completed [final_dims:{final_dims}]")
        m, n = self.AX.shape
        bin_size = n // final_dims
        bebining_martix = self.AX[:, :bin_size * final_dims]
        reshaped_matrix = bebining_martix.reshape(m, final_dims, bin_size)  # 重塑矩阵，使每 bin_factor 列作为一个分组
        self.AX = numpy.mean(reshaped_matrix, axis=2)  # 对每组列计算平均值



if __name__ == '__main__':
    DMR = DataManager(isICRAF=False, target=None)
