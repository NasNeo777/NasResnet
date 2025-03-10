from torch import nn

from model.common import BasicBlock


class ResNet18Model(nn.Module):
    def __init__(self, ):
        super(ResNet18Model, self).__init__()
        self.conv = nn.Sequential(
            BasicBlock(3, 16, )
        )
