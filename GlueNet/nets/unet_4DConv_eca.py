import torch
import torch.nn as nn

from nets.atten.ECA import ECA_layer


class unetUp(nn.Module):
    def __init__(self, in_size, out_size, k_size=3):
        super(unetUp, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)
        self.eca = ECA_layer(channel=out_size, k_size=k_size)

    def forward(self, inputs1, inputs2):
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.eca(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)
        return outputs


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=3, dilation=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=3, dilation=3),
            nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=3, dilation=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=3, dilation=3),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        c1 = self.conv1(x)
        p1 = self.pool1(c1)

        c2 = self.conv2(p1)
        p2 = self.pool2(c2)

        c3 = self.conv3(p2)
        p3 = self.pool3(c3)

        c4 = self.conv4(p3)

        return c1, c2, c3, c4


class Unet(nn.Module):
    def __init__(self, num_classes=21, k_size=3):
        super(Unet, self).__init__()

        self.encoder = Encoder()

        self.up_concat3 = unetUp(256 + 512, 256, k_size=k_size)
        self.up_concat2 = unetUp(128 + 256, 128, k_size=k_size)
        self.up_concat1 = unetUp(64 + 128, 64, k_size=k_size)

        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, inputs):
        c1, c2, c3, c4 = self.encoder(inputs)

        up3 = self.up_concat3(c3, c4)
        up2 = self.up_concat2(c2, up3)
        up1 = self.up_concat1(c1, up2)

        final = self.final(up1)

        return final