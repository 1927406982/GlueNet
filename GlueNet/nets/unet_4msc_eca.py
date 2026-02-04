import torch
import torch.nn as nn

from nets.atten.ECA import ECA_layer


# 多尺度卷积模块
class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, base_channels):
        """
        多尺度卷积模块
        :param in_channels: 输入通道数
        :param base_channels: 基础输出通道数（每个分支）
        """
        super().__init__()

        # 3x3卷积分支
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # 5x5卷积分支（使用膨胀卷积实现）
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3,
                      padding=2, dilation=2),  # 等效5x5
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # 7x7卷积分支（使用膨胀卷积实现）
        self.conv7x7 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3,
                      padding=3, dilation=3),  # 等效7x7
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # 通道融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(base_channels * 3, base_channels, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        feat3 = self.conv3x3(x)
        feat5 = self.conv5x5(x)
        feat7 = self.conv7x7(x)
        fused = torch.cat([feat3, feat5, feat7], dim=1)
        return self.fusion(fused)


# 改进的编码器模块
class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, apply_pool=True):
        """
        编码器模块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param apply_pool: 是否应用下采样
        """
        super().__init__()

        self.ms_conv = nn.Sequential(
            MultiScaleConv(in_channels, out_channels),
            MultiScaleConv(out_channels, out_channels)  # 双重多尺度特征提取
        )

        self.pool = nn.MaxPool2d(2, 2) if apply_pool else None
        # 增加ECA模块（在跳跃连接路径）
        self.eca = ECA_layer(out_channels)  # 通道数与输出通道一致

    def forward(self, x):
        x = self.ms_conv(x)

        # 对跳跃连接特征应用ECA
        skip = self.eca(x)  # <-- 这里插入注意力机制
        if self.pool is not None:
            return self.pool(x),skip
        return x,skip


# 修改后的编码器
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        # 四个下采样阶段
        self.block1 = EncoderBlock(3, 64)
        self.block2 = EncoderBlock(64, 128)
        self.block3 = EncoderBlock(128, 256)
        self.block4 = EncoderBlock(256, 512, apply_pool=False)  # 最后一层不下采样

    def forward(self, x):
        # 下采样并保存跳跃连接特征
        x, skip1 = self.block1(x)  # [B,64,H/2,W/2], [B,64,H,W]
        x, skip2 = self.block2(x)  # [B,128,H/4,W/4], [B,128,H/2,W/2]
        x, skip3 = self.block3(x)  # [B,256,H/8,W/8], [B,256,H/4,W/4]
        x, skip4 = self.block4(x)  # [B,512,H/8,W/8], [B,512,H/8,W/8]

        return skip1, skip2, skip3, x  # 保持与原结构输出格式兼容


# 保持原始解码器和UNet结构不变
class unetUp(nn.Module):
    def __init__(self, in_size, out_size):
        super(unetUp, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs1, inputs2):
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)
        return outputs


class Unet(nn.Module):
    def __init__(self, num_classes=21):
        super(Unet, self).__init__()

        self.encoder = Encoder()

        # 解码器（保持原始结构）
        self.up_concat3 = unetUp(256 + 512, 256)  # 处理skip3和底层特征
        self.up_concat2 = unetUp(128 + 256, 128)  # 处理skip2和上采样特征
        self.up_concat1 = unetUp(64 + 128, 64)  # 处理skip1和上采样特征

        # 最终分类层
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, inputs):
        # 编码器前向
        skip1, skip2, skip3, bottom = self.encoder(inputs)

        # 解码器前向
        up3 = self.up_concat3(skip3, bottom)  # [B,256,H/4,W/4]
        up2 = self.up_concat2(skip2, up3)  # [B,128,H/2,W/2]
        up1 = self.up_concat1(skip1, up2)  # [B,64,H,W]

        return self.final(up1)


# # 验证网络结构
# if __name__ == "__main__":
#     # 测试数据：batch_size=2, 3通道，256x256
#     x = torch.randn(2, 3, 256, 256)
#
#     # 初始化模型
#     model = Unet(num_classes=21)
#
#     # 前向传播
#     output = model(x)
#
#     print("输入尺寸:", x.shape)
#     print("输出尺寸:", output.shape)  # 预期: [2,21,256,256]
#     print("参数量:", sum(p.numel() for p in model.parameters()) / 1e6, "M")