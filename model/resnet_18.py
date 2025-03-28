import torch
from torch import nn
from model.common import BasicBlock
from torchinfo import summary
from collections import OrderedDict


class ResNetModel(nn.Module):
    def __init__(self, number_cls=1000, layers_name=34):
        super(ResNetModel, self).__init__()
        # 如果不指定 layers，则使用 ResNet34 的配置 [3, 4, 6, 3]
        map = {
            18: [2, 2, 2, 2],
            34: [3, 4, 6, 3]
        }
        if layers_name not in map.keys():
            layers_name = 34
        layers = map[layers_name]
        self.number_cls = number_cls

        self.conv1 = nn.Sequential(OrderedDict([
            ('conv', nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)),
            ('bn', nn.BatchNorm2d(64)),
            ('relu', nn.ReLU(inplace=True))
        ]))

        self.conv_2x = nn.Sequential(OrderedDict([
            ('maxpool', nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
            ('layer1', self._build_layer(64, 64, is_down_sample=False, repeat=layers[0]))
        ]))

        self.conv_3x = self._build_layer(64, 128, is_down_sample=True, repeat=layers[1])
        self.conv_4x = self._build_layer(128, 256, is_down_sample=True, repeat=layers[2])
        self.conv_5x = self._build_layer(256, 512, is_down_sample=True, repeat=layers[3])
        self.adv = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, number_cls)
        self._init_weights()

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv_2x(out)
        out = self.conv_3x(out)
        out = self.conv_4x(out)
        out = self.conv_5x(out)
        out = self.adv(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

    def _build_layer(self, in_channel, out_channel, is_down_sample=True, repeat=2):
        layers = OrderedDict()
        if is_down_sample:
            # 第一块可能需要降采样
            down_sample = nn.Sequential(OrderedDict([
                ('conv', nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=2, bias=False)),
                ('bn', nn.BatchNorm2d(out_channel))
            ]))
            stride = 2
        else:
            down_sample = None
            stride = 1

        layers['block0'] = BasicBlock(in_channel, out_channel, stride, down_sample=down_sample)
        for i in range(1, repeat):
            layers[f'block{i}'] = BasicBlock(out_channel, out_channel, stride=1, down_sample=None)
        return nn.Sequential(layers)

    def _init_weights(self):
        """对模型进行 Kaiming 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


if __name__ == '__main__':
    img = torch.randn((3, 3, 224, 224))
    model = ResNetModel()
    model.train()
    out = model(img)
    print(out.size())
    summary(model, input_size=(3, 3, 224, 224))
