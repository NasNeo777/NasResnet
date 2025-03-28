import torch
import torch.nn as nn
from tensorboard import summary


class BasicBlock(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, down_sample=None, isShort=True):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)  # 每个 BasicBlock 单独创建 ReLU
        self.down_sample = down_sample
        self.isShort = isShort

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.isShort:
            if self.down_sample:
                identity = self.down_sample(identity)
            out = out + identity
        out = self.relu(out)
        return out


if __name__ == '__main__':
    random_img = torch.randn((3, 3, 244, 244))
    down_sample = nn.Conv2d(3, 64, kernel_size=1, stride=1, padding=0, bias=False)
    block = BasicBlock(3, 64, down_sample=down_sample)
    block.train()
    out = block(random_img)
    print(out.size())
    summary(block, input_size=(3, 3, 224, 224))
