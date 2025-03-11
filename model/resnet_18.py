import torch
from torch import nn

from model.common import BasicBlock


class ResNet18Model(nn.Module):
    def __init__(self, number_cls=10):
        super(ResNet18Model, self).__init__()
        self.number_cls = number_cls
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

        )
        self.conv_2x = nn.Sequential(
            nn.MaxPool2d(3, 2, 1),
            self._build_layer(64, 64, is_down_sample=False),
        )
        self.conv_3x = self._build_layer(64, 128)
        self.conv_4x = self._build_layer(128, 256)
        self.conv_5x = self._build_layer(256, 512)
        self.adv = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, self.number_cls)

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
        tail = [BasicBlock(out_channel, out_channel, 1, None),
                BasicBlock(out_channel, out_channel, 1, None), ]
        tail = [tail for _ in range(repeat - 1)]
        return nn.Sequential(
            BasicBlock(in_channel, out_channel, stride, down_sample=down_sample),
            BasicBlock(out_channel, out_channel, 1, None),
            *tail
        )


if __name__ == '__main__':
    img = torch.randn((3, 3, 224, 224))
    model = ResNet18Model()
    model.train()
    out = model(img)
    print(out.size())
