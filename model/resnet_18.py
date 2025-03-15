import torch
from torch import nn

from model.common import BasicBlock
from torchinfo import summary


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
            nn.Dropout(0.5),
            nn.Linear(512, number_cls)
        )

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


if __name__ == '__main__':
    img = torch.randn((3, 3, 224, 224))
    model = ResNetModel()
    model.train()
    out = model(img)
    print(out.size())
    summary(model, input_size=(3, 3, 224, 224))
