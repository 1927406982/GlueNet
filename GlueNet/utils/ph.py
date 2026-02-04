import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# 读取txt文件中的数据
file_path_C = r'D:\software\Pycharm\Projects\unet-pytorch-3target\loss和混淆矩阵2\CladdingNet\epoch_val_loss.txt'
data_C = pd.read_csv(file_path_C, header=None, names=['CladdingNet'], index_col=None)  # 假设数据文件每行一个数据点
data_C.index = pd.Index(data_C.index + 1, name='Date')

file_path_R = r'D:\software\Pycharm\Projects\unet-pytorch-3target\loss和混淆矩阵2\ResNet\epoch_val_loss.txt'
data_R = pd.read_csv(file_path_R, header=None, names=['ResNet'], index_col=None)  # 假设数据文件每行一个数据点
data_R.index = pd.Index(data_R.index + 1, name='Date')

file_path_D = r'D:\software\Pycharm\Projects\unet-pytorch-3target\loss和混淆矩阵2\Deeplab\epoch_val_loss.txt'
data_D = pd.read_csv(file_path_D, header=None, names=['Deeplab'], index_col=None)  # 假设数据文件每行一个数据点
data_D.index = pd.Index(data_C.index , name='Date')

file_path_P = r'D:\software\Pycharm\Projects\unet-pytorch-3target\loss和混淆矩阵2\PSPNet\epoch_val_loss.txt'
data_P = pd.read_csv(file_path_P, header=None, names=['PSPNet'], index_col=None)  # 假设数据文件每行一个数据点
data_P.index = pd.Index(data_R.index , name='Date')

# 定义Savitzky-Golay滤波器平滑函数
def smooth_curve_savgol(x, y, window_length=15, polyorder=3):
    y_smooth = savgol_filter(y, window_length, polyorder)
    return x, y_smooth

# 绘制图表
plt.figure(figsize=(8, 6))  # 设置图表大小

# 简单示例：绘制折线图，并应用Savitzky-Golay滤波器平滑
smoothed_C = smooth_curve_savgol(data_C.index, data_C['CladdingNet'].values)
smoothed_R = smooth_curve_savgol(data_R.index, data_R['ResNet'].values)
smoothed_D = smooth_curve_savgol(data_D.index, data_D['Deeplab'].values)
smoothed_P = smooth_curve_savgol(data_P.index, data_P['PSPNet'].values)

plt.plot(smoothed_C[0], smoothed_C[1], marker=' ', linestyle='-', color='red', linewidth=2, label='CladdingNet')
plt.plot(smoothed_R[0], smoothed_R[1], marker=' ', linestyle='-', color='black', linewidth=2, label='ResNet')
plt.plot(smoothed_D[0], smoothed_D[1], marker=' ', linestyle='-', color='green', linewidth=2, label='Deeplab')
plt.plot(smoothed_P[0], smoothed_P[1], marker=' ', linestyle='-', color='blue', linewidth=2, label='PSPNet')

plt.ylim([0, 0.5])  # 设定纵坐标范围为 [0, 0.5]
plt.yticks(np.arange(0, 0.55, 0.05))

plt.xlabel('Epoch')
plt.ylabel('Smooth Val Loss')
plt.legend()

plt.grid(True)  # 添加网格线
plt.tight_layout()  # 调整布局，防止部分内容被切掉


plt.show()

