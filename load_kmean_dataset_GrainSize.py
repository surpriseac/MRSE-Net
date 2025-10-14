from pathlib import Path

import numpy
import pandas
from scipy import signal
from sklearn.cluster import KMeans


def SG(AX, window_length=42, polyorder=2):
    print(f"#DataManager SG window_length:{window_length}, polyorder:{polyorder}")
    return numpy.apply_along_axis(
        lambda row: signal.savgol_filter(row, window_length, polyorder, deriv=0),
        axis=1,
        arr=AX
    )


def PAA(AX, final_dims=128):
    m, n = AX.shape
    bin_size = n // final_dims
    bebining_martix = AX[:, :bin_size * final_dims]
    reshaped_matrix = bebining_martix.reshape(m, final_dims, bin_size)  # 重塑矩阵，使每 bin_factor 列作为一个分组
    print(f"#DataManager PAA final_dims:{final_dims}")
    return numpy.mean(reshaped_matrix, axis=2)  # 对每组列计算平均值


if __name__ == '__main__':
    path = Path(r'./ICRAF_ALL_P4200_V11.csv')
    wavelength = [f"spc.{i:g}" for i in numpy.arange(400, 2500, step=2)]
    tragets = ['clay', 'silt', 'sand']
    Title = wavelength + tragets
    Data = pandas.read_csv(path, header=0)
    Data = Data[Title]
    Data = Data.dropna(subset=tragets, how='any')
    AY = Data[tragets]
    kmeans = KMeans(n_clusters=12, random_state=42)
    Data['soil_cluster'] = kmeans.fit_predict(AY).astype(int)
    Data.to_csv(r"./LUCAS_P1050_V3_C", index=False)
