import torch
from torch import nn
import netron
from model.common import BasicBlock
from torchinfo import summary
from torchviz import make_dot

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
def runPrint():
    img = torch.randn((3, 3, 224, 224))
    model = ResNetModel()
    model.train()
    out = model(img)
    print(out.size())
    summary(model, input_size=(3, 3, 224, 224))
    model.eval().cpu()  # cpu推理
    batch_size = 1  # 批处理大小
    input_shape = (3, 224, 224)  # 输入数据,我这里是灰度训练所以1代表是单通道，RGB训练是3，128是图像输入网络的尺寸
    x = torch.randn(batch_size, *input_shape).cpu()  # 生成张量
    export_onnx_file = "./mobilenetv3-40-regular.onnx"  # 要生成的ONNX文件名
    torch.onnx.export(model,
                  x,
                  export_onnx_file,
                  opset_version=10,
                  do_constant_folding=True,  # 是否执行常量折叠优化
                  input_names=["input"],  # 输入名
                  output_names=["output"],  # 输出名
                  dynamic_axes={"input": {0: "batch_size"},  # 批处理变量
                                "output": {0: "batch_size"}})
if __name__ == '__main__':
    img = torch.randn((3, 3, 224, 224))
    model = ResNetModel()
    model.train()
    out = model(img)
    print(out.size())
    summary(model, input_size=(3, 3, 224, 224))
    graph_forward = make_dot(out)
    graph_forward.render(filename='./graph_forward', view=False, format='pdf')
