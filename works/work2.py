from torch import nn

from model.common import BasicBlock


class Work2Model(nn.Module):
    def __init__(self):
        super(Work2Model, self).__init__()
        down_sample = nn.Conv2d(3, 64, kernel_size=1, stride=1, padding=0, bias=False)
        self.block = BasicBlock(3, 64, down_sample=down_sample)
        self.ada_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        out = self.block(x)
        out = self.ada_pool(out)
        out = self.fc(out)
        return out


if __name__ == '__main__':
    model = Work2Model()
    epochs = 10
