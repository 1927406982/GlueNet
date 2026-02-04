import torch
import torch.nn as nn

from nets.resnet import resnet50
from nets.vgg_4 import VGG16





class unetUp(nn.Module):
    def __init__(self, in_size, out_size):
        super(unetUp, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs1, inputs2):
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        # 进行拼接
        # outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)
        return outputs


class Unet(nn.Module):
    def __init__(self, num_classes=21, pretrained=False, backbone='vgg'):
        super(Unet, self).__init__()
        if backbone == 'vgg':
            self.vgg = VGG16(pretrained=pretrained)
            in_filters = [64, 128, 256, 512]

        elif backbone == "resnet50":
            self.resnet = resnet50(pretrained=pretrained)
            in_filters = [192, 512, 1024, 3072]
        else:
            raise ValueError('Unsupported backbone - `{}`, Use vgg, resnet50.'.format(backbone))
        out_filters = [64, 128, 256, 512]

        # upsampling
        # ---------------------------#
        #   定义三层上采样结构
        #   输入通道数 = 浅层通道 + 深层通道
        # ---------------------------#
        # # 64,64,512   处理最深层特征4
        # self.up_concat4 = unetUp(512 + 256, 512)
        # # 128,128,256  处理中间层3
        # self.up_concat3 = unetUp(512 + 128, 256)
        # # 256,256,128   处理中间层2
        # self.up_concat2 = unetUp(256 + 64, 128)
        # # 512,512,64    处理最浅层1
        # self.up_concat1 = unetUp(128, 64)

        # 三层上采样结构
        self.up_concat3 = unetUp(in_filters[2] + out_filters[3], out_filters[2])  # 处理feat3+feat4
        self.up_concat2 = unetUp(in_filters[1] + out_filters[2], out_filters[1])  # 处理feat2+上一层输出
        self.up_concat1 = unetUp(in_filters[0] + out_filters[1], out_filters[0])  # 处理feat1+上一层输出

        self.final = nn.Conv2d(out_filters[0], num_classes, kernel_size=1)

        self.backbone = backbone

    def forward(self, inputs):
        if self.backbone == "vgg":
            [feat1, feat2, feat3, feat4] = self.vgg.forward(inputs)
            # print("feat1.shape",feat1.shape)
            # print("feat2.shape", feat2.shape)
            # print("feat3.shape", feat3.shape)
            # print("feat4.shape", feat4.shape)
        elif self.backbone == "resnet50":
            [feat1, feat2, feat3, feat4, feat5] = self.resnet.forward(inputs)

        # 上采样
        up3 = self.up_concat3(feat3, feat4)
        # print("up3.shape", up3.shape)
        up2 = self.up_concat2(feat2, up3)
        # print("up2.shape", up2.shape)
        up1 = self.up_concat1(feat1, up2)


        # up4 = self.up_concat4(feat3, feat4)
        # print("up4.shape", up4.shape)
        # up3 = self.up_concat3(feat2,up4 )
        # print("up3.shape", up3.shape)
        # up2 = self.up_concat2(feat1,up3 )
        # print("up2.shape", up2.shape)
        # up1 = self.up_concat1(up2)
        #
        # if self.up_conv != None:
        #     up1 = self.up_conv(up1)

        final = self.final(up1)

        return final

    def freeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = False
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = True
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = True
