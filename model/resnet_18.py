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
            nn.MaxPool2d(3, 2, 1)
        )

    def forward(self, x):
        out = self.conv1(x)
        return out


if __name__ == '__main__':
    img = torch.randn((1, 3, 224, 224))
    model = ResNet18Model()
    model.train()
    out = model(img)
    print(out.size())
