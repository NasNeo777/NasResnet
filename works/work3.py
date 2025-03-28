import json
import os.path

import torch
import tqdm
from matplotlib import pyplot as plt
from torch import nn, optim
from torch import nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import StepLR

from config.nas_dev import getDev
from datas.load_data import load_MNIST_data, load_cf_data
from model.common import BasicBlock


class Work3Model(nn.Module):
    def __init__(self, isShort, relu=nn.ReLU()):
        super(Work3Model, self).__init__()
        down_sample = nn.Conv2d(3, 16, kernel_size=1, stride=1, padding=0, bias=False)
        down_sample2 = nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0, bias=False)
        self.block = nn.Sequential(
            BasicBlock(3, 16, down_sample=down_sample, isShort=isShort, relu=relu),
            BasicBlock(16, 32, down_sample=down_sample2, isShort=isShort, relu=relu),
            BasicBlock(32, 32, isShort=isShort, relu=relu),
            BasicBlock(32, 32, isShort=isShort, relu=relu),

        )
        self.adv_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        out = self.block(x)
        out = self.adv_pool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_fn = nn.CrossEntropyLoss()
    test_loss = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    avg_loss = test_loss / len(test_loader)
    return accuracy, avg_loss


def Run(isShort=True, relu=nn.ReLU(), name="relu"):
    dev = getDev()
    model = Work3Model(isShort,relu=relu).to(dev)
    model.train()

    epochs = 10
    lr = 1e-2  # 调整学习率
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.7)  # 学习率衰减
    loss_fn = nn.CrossEntropyLoss()

    train_loader, test_loader = load_cf_data("../datas/cf10")

    # 记录 Loss
    loss_list = []
    accuracy_list = []
    test_loss_list = []

    for epoch in range(epochs):
        datas_loader = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for datas in datas_loader:
            img, label = datas
            img, label = img.to(dev), label.to(dev)

            optimizer.zero_grad()
            out = model(img)
            loss = loss_fn(out, label)
            loss.backward()
            optimizer.step()

            loss_list.append(loss.item())
            datas_loader.set_postfix({"Loss": f"{loss.item():.6f}"}, refresh=True)
        accuracy, test_loss = evaluate(model, test_loader, dev)
        accuracy_list.append(accuracy)
        test_loss_list.append(test_loss)
        print(f"Test Accuracy: {accuracy * 100:.2f}%")
        print(f"Test Loss: {test_loss:.6f}")
        # 更新学习率
        scheduler.step()

    # 训练结束后保存模型
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/work3.pth")

    # 绘制 Loss 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_list) + 1), loss_list, marker='o', linestyle='-', color='b', label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid()
    plt.legend()
    plt.savefig("checkpoint/loss_curve.png")
    plt.show()

    # 绘制准确率曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(accuracy_list) + 1), accuracy_list, marker='s', linestyle='-', color='r',
             label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Test Accuracy Curve")
    plt.grid()
    plt.legend()
    plt.savefig("checkpoint/accuracy_curve.png")
    plt.show()

    # 绘制测试损失曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(test_loss_list) + 1), test_loss_list, marker='^', linestyle='-', color='g', label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Test Loss")
    plt.title("Test Loss Curve")
    plt.grid()
    plt.legend()
    plt.savefig("checkpoint/test_loss_curve.png")
    plt.show()
    with open(f"models/{name}_loss.json", "w") as loss_json_file:
        json.dump(loss_list, loss_json_file, indent=4)
    with open(f"models/{name}_acc.json", "w") as acc_json_file:
        json.dump(accuracy_list, acc_json_file, indent=4)
    with open(f"models/{name}_test_loss.json", "w") as test_loss_json_file:
        json.dump(test_loss_list, test_loss_json_file, indent=4)


if __name__ == '__main__':
    Run(relu=nn.LeakyReLU(),name="leaky_relu")
    Run(relu=nn.Hardswish(),name="hardswish")
    Run()

