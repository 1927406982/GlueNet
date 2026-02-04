import torch.nn as nn
from torch.hub import load_state_dict_from_url

from nets.atten.ECA import ECA_layer


class VGG(nn.Module):
    def __init__(self, features, num_classes=1000):
        super(VGG, self).__init__()
        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        self._initialize_weights()
        # self.eca = ECA_layer(512)
        # 在VGG模型中根据层的通道数传入ECA层
        self.eca1 = ECA_layer(64)  # feat1的通道数
        self.eca2 = ECA_layer(128)  # feat2的通道数
        self.eca3 = ECA_layer(256)  # feat3的通道数
        self.eca4 = ECA_layer(512)  # feat4的通道数
        self.eca5 = ECA_layer(512)  # feat5的通道数

    def forward(self, x):

        # 从特征提取层中提取各个阶段的特征
        feat1 = self.features[:4](x)
        feat1 = self.eca1(feat1)  # 在 feat1 后插入 ECA模块

        feat2 = self.features[4:9](feat1)
        feat2 = self.eca2(feat2)  # 在 feat2 后插入 ECA模块

        feat3 = self.features[9:16](feat2)
        # feat3 = self.eca3(feat3)  # 在 feat3 后插入 ECA模块

        feat4 = self.features[16:23](feat3)
        # feat4 = self.eca4(feat4)  # 在 feat4 后插入 ECA模块

        feat5 = self.features[23:-1](feat4)
        # feat5 = self.eca5(feat5)  # 在 feat5 后插入 ECA模块

        # 返回所有的特征图
        return [feat1, feat2, feat3, feat4, feat5]

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def make_layers(cfg, batch_norm=False, in_channels = 3):
    layers = []
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)
# 512,512,3 -> 512,512,64 -> 256,256,64 -> 256,256,128 -> 128,128,128 -> 128,128,256 -> 64,64,256
# 64,64,512 -> 32,32,512 -> 32,32,512
cfgs = {
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']
}


def VGG16(pretrained, in_channels = 3, **kwargs):
    model = VGG(make_layers(cfgs["D"], batch_norm = False, in_channels = in_channels), **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url("https://download.pytorch.org/models/vgg16-397923af.pth", model_dir="./model_data")

        state_dict.pop('eca.conv.weight',None)

        model.load_state_dict(state_dict,strict=False)
    
    del model.avgpool
    del model.classifier

    if hasattr(model, 'eca'):
        # Assuming you have an ECA layer in your model, you can initialize it randomly.
        # Here's an example for ECA (if it's a Conv2D layer, adjust accordingly).
        model.eca.conv.weight.data.normal_(0, 0.01)  # Initialize with small random values

    return model
