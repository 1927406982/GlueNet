import torch
import torch.nn as nn


class ELCA(nn.Module):
    """构建一个 ELCA 模块。

    参数:
        channel:输入特征层的通道数
        kernel_size:自适应选择一维卷积的大小,,综合选择 k_size = 5
    """
    def __init__(self,channel,k_size=5):
        super(ELCA, self).__init__()

        # 全局平均池化层，用于将每个通道的空间信息压缩成一个值
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # 一维卷积层，用于捕捉通道之间的交互信息
        # 1. 输入通道数为1，因为经过全局平均池化后，每个特征图都变成了1x1
        # 2. 输出通道数为1，因为我们不想改变通道数量，只是调整权重
        # 3. kernel_size=k_size，指定卷积核的大小
        # 4. padding=(k_size - 1) // 2，用于保持卷积后的张量长度与输入一致
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)

        # 1D 卷积层，使用分组卷积，卷积核大小为 Kernel_size
        self.con1 = nn.Conv1d(in_channels=channel, out_channels=channel, kernel_size=k_size, padding=(k_size - 1) // 2,bias=False)

        # 在 __init__ 中添加缩放参数
        self.scale = nn.Parameter(torch.ones(1))  # 可学习缩放因子

        # Sigmoid激活函数，将输出的范围限制在(0, 1)之间
        self.sigmoid = nn.Sigmoid()
        self.swish = nn.SiLU()
        self.relu = nn.ReLU()

    def forward(self, input):
        """
        前向传播函数。
        参数:
        - input (torch.Tensor): 输入特征图(张量)，形状为 (batch_size, channels, height, width)
        返回:
        - torch.Tensor: 应用边缘注意力(ela)后的特征图,经过eca处理后的输出张量
        """
        b, c, h, w = input.size()  # 获取输入特征图的形状
        """池化操作"""
        # 在宽度方向上进行平均池化
        x_h = torch.mean(input, dim=3, keepdim=True).view(b, c, h)
        # 在高度方向上进行平均池化
        x_w = torch.mean(input, dim=2, keepdim=True).view(b, c, w)
        # 使用全局平均池化将每个通道的空间维度 (H, W) 压缩到 1x1
        # 输出张量的形状将变为 [batch_size, channels, 1, 1]
        y = self.avg_pool(input)
        """1d卷积"""
        # 对池化后的特征图应用 1D 卷积
        # x_h = self.con1(x_h)  # [b, c, h]
        # x_w = self.con1(x_w)  # [b, c, w]
        x_h = self.con1(x_h).view(b, c, h)
        x_w = self.con1(x_w).view(b, c, w)

        # 去掉最后一个维度，并交换第二个和第三个维度
        # y.squeeze(-1) 的形状是 [batch_size, channe ls, 1]
        # y.transpose(-1, -2) 交换后的形状是 [batch_size, 1, channels]
        y = y.squeeze(-1).transpose(-1, -2)
        # 通过一维卷积处理，卷积核大小是 k_size
        # 形状保持 [batch_size, 1, channels]，内容经过一维卷积核处理
        y = self.conv(y)
        # 再次交换维度，恢复原始的通道顺序
        # y.transpose(-1, -2) 将形状从 [batch_size, 1, channels] 变为 [batch_size, channels, 1]
        y = y.transpose(-1, -2)
        # 恢复被去掉的维度，将形状从 [batch_size, channels, 1] 变为 [batch_size, channels, 1, 1]
        y = y.unsqueeze(-1)
        # 对卷积后的特征图进行归一化和激活，并 reshape 回来
        x_h = x_h.view(b, c, h, 1)  # self.sigmoid(x_h).view(b, c, h, 1)  # [b, c, h, 1]
        x_w = x_w.view(b, c, 1, w)  # self.sigmoid(x_w).view([b, c, 1, w]
        # 使用 Sigmoid 激活函数将输出限制在 (0, 1) 之间
        # y = self.sigmoid(y)

        weight = x_h * x_w * y
        weight = self.swish(weight)  # * self.scale  # Swish + 可学习缩放

        # 返回结果
        return  input * weight

#if __name__ == "__main__":
    # 创建一个形状为 [batch_size, channels, height, width] 的虚拟输入张量
    #input = torch.randn(1, 32, 256, 256)
    #elca = ELCA(channel=32, k_size=5)
   # output = elca(input)
  #  print(output.size())


