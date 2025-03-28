# 如何在imagenet 1k (2012版本) 从零训练 resnet 34

## 第一步

- 下载数据集。大概140G左右。
- 因为我是用的云服务器，这个平台自带数据集，所以我只要解压缩就行了。

## 第二步

- 准备模型。
- 这是抽象出来的组件部分。

```python 
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, down_sample=None, isShort=True, relu=nn.ReLU()):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.relu = relu
        self.down_sample = down_sample
        self.isShort = isShort

    def forward(self, x):
        identify = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.isShort:
            if self.down_sample:
                identify = self.down_sample(identify)
            out = out + identify
        out = self.relu(out)
        return out

```

- 这是模型整体部分，⚠️注意，这里使用了**Kaiming 初始化**，这样可以让模型更加稳定。

```python 
from torch import nn
from model.common import BasicBlock


class ResNetModel(nn.Module):
    def __init__(self, number_cls=10, layers=None):
        super(ResNetModel, self).__init__()
        if layers is None:
            layers = [3, 4, 6, 3]
        self.number_cls = number_cls
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

        )
        self.conv_2x = nn.Sequential(
            nn.MaxPool2d(3, 2, 1),
            self._build_layer(64, 64, is_down_sample=False, repeat=layers[0]),

        )
        self.conv_3x = self._build_layer(64, 128, repeat=layers[1])
        self.conv_4x = self._build_layer(128, 256, repeat=layers[2])
        self.conv_5x = self._build_layer(256, 512, repeat=layers[3])
        self.adv = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
            nn.Linear(512, number_cls)
        )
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
        down_sample = None
        stride = 1
        if is_down_sample:
            down_sample = nn.Sequential(
                nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(out_channel)
            )
            stride = 2

        tails = [BasicBlock(out_channel, out_channel, 1, None) for _ in range((repeat - 1) * 2)]
        return nn.Sequential(
            BasicBlock(in_channel, out_channel, stride, down_sample=down_sample),
            BasicBlock(out_channel, out_channel, 1, None),
            *tails
        )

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
```

## 第三步

- 训练模型