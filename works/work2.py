import os.path

import torch
import tqdm
from matplotlib import pyplot as plt
from torch import nn
from torch import nn
from torch.optim import SGD, AdamW

from config.nas_dev import nas_device
from datas.load_data import load_MNIST_data
from model.common import BasicBlock


class Work2Model(nn.Module):
    def __init__(self, isShort):
        super(Work2Model, self).__init__()
        down_sample = nn.Conv2d(1, 16, kernel_size=1, stride=1, padding=0, bias=False)
        down_sample2 = nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0, bias=False)
        down_sample3 = nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0, bias=False)
        down_sample4 = nn.Conv2d(64, 32, kernel_size=1, stride=1, padding=0, bias=False)
        self.block = nn.Sequential(
            BasicBlock(1, 16, down_sample=down_sample, isShort=isShort),
            BasicBlock(16, 32, down_sample=down_sample2, isShort=isShort),
            BasicBlock(32, 64, isShort=isShort, down_sample=down_sample3),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 64, isShort=isShort),
            BasicBlock(64, 32, isShort=isShort, down_sample=down_sample4),
            BasicBlock(32, 32, isShort=isShort),

        )
        self.ada_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        out = self.block(x)
        out = self.ada_pool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


def Run(isShort=True):
    dev = nas_device
    model = Work2Model(isShort)
    model.to(dev)
    model = model.train()
    epochs = 3
    optimizer = AdamW(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()
    train_loader, test_loader = load_MNIST_data("../datas/mnist")
    for epoch in range(epochs):
        datas_loader = tqdm.tqdm(train_loader)
        for datas in datas_loader:
            img, label = datas
            img = img.to(dev)
            label = label.to(dev)
            optimizer.zero_grad()
            out = model(img)
            loss = loss_fn(out, label)
            datas_loader.set_postfix({
                "Loss": f"{loss.item():.6f}",
            }, refresh=True)
            loss.backward()
            optimizer.step()
    if not os.path.exists("models"):
        os.makedirs("models")

    # torch.save(model.state_dict(), "models/work2.pth")
    # 绘制参数梯度范数的直方图
    for name, p in model.named_parameters():
        if p.grad is not None:
            print(f"{name}: {p.grad.norm().item()}")

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    plt.hist(grad_norms, bins=50, alpha=0.75)
    plt.xlabel("Gradient Norm")
    plt.ylabel("Frequency")
    plt.title("Distribution of Gradient Norms")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    Run(True)
    Run(False)
