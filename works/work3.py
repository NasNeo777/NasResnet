import os.path

import torch
import tqdm
from matplotlib import pyplot as plt
from torch import nn, optim
from torch import nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import StepLR

from config.nas_dev import nas_device
from datas.load_data import load_MNIST_data, load_cf_data
from model.common import BasicBlock


class Work3Model(nn.Module):
    def __init__(self, isShort):
        super(Work3Model, self).__init__()
        down_sample = nn.Conv2d(1, 16, kernel_size=1, stride=1, padding=0, bias=False)
        down_sample2 = nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0, bias=False)
        self.block = nn.Sequential(
            BasicBlock(1, 16, down_sample=down_sample, isShort=isShort),
            BasicBlock(16, 32, down_sample=down_sample2, isShort=isShort),
            BasicBlock(32, 32, isShort=isShort),
            BasicBlock(32, 32, isShort=isShort),

        )
        self.adv_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        out = self.block(x)
        out = self.adv_pool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


def Run(isShort=True):
    dev = nas_device
    model = Work3Model(isShort).to(dev)
    model.train()

    epochs = 3
    lr = 1e-3  # 调整学习率
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.7)  # 学习率衰减
    loss_fn = nn.CrossEntropyLoss()

    train_loader, test_loader = load_cf_data("../datas/cf10")

    # 记录 Loss
    loss_list = []

    for epoch in range(epochs):
        epoch_loss = 0
        datas_loader = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for datas in datas_loader:
            img, label = datas
            img, label = img.to(dev), label.to(dev)

            optimizer.zero_grad()
            out = model(img)
            loss = loss_fn(out, label)
            loss.backward()
            optimizer.step()

            # 记录 Loss
            epoch_loss += loss.item()
            datas_loader.set_postfix({"Loss": f"{loss.item():.6f}"}, refresh=True)

        # 计算并存储平均 Loss
        avg_loss = epoch_loss / len(train_loader)
        loss_list.append(avg_loss)

        # 更新学习率
        scheduler.step()

    # 训练结束后保存模型
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/work3.pth")

    # 绘制 Loss 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), loss_list, marker='o', linestyle='-')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid()
    plt.savefig("models/loss_curve.png")
    plt.show()


if __name__ == '__main__':
    Run()
