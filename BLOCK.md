# 如何在imagenet 1k (2012版本) 从零训练 resnet 34

### 我的代码，用torch实现的。 top 1 准确率能到达原论文的水平

- 原论文的结果是：其Top-1准确率大约为73.3%，Top-5准确率大约为91.2%。
- 我的复现结果是：Epoch 87: Top-1 Accuracy: 75.41% | Top-5 Accuracy: 92.54% | Test Loss: 1.904041
- 是超过原论文的，当然，这少不了时代的进步，新技术的普及和GPT先生🧑‍🏫的功劳
- 我给一下原论文： https://arxiv.org/abs/1512.03385   pdf下载 https://arxiv.org/pdf/1512.03385.pdf
- 我用torch实现的版本，包括训练方法等。  https://github.com/JiJiBo/NasResnet
- 我的权重

```word
链接: https://pan.baidu.com/s/1d_XzEsjt16gEUcFHKQeuqQ 提取码: abot 
--来自百度网盘超级会员v8的分享
```

## 第一步

- 下载数据集。大概140G左右。
- 因为我是用的云服务器，这个平台自带数据集，所以我只要解压缩就行了。
- 数据增强我用了 **AutoAugment**
- 可以参考 [AutoAugment](https://github.com/tensorflow/tpu/blob/master/models/official/efficientnet/autoaugment.py)
- 此外，记住，训练时和测试时的数据处理，**不要完全一致**。要不效果不好。

```python
from torchvision import transforms
from torchvision.transforms.autoaugment import AutoAugment, AutoAugmentPolicy

transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    AutoAugment(policy=AutoAugmentPolicy.IMAGENET),
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.33)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize(256),  # 调整短边 256
    transforms.CenterCrop(224),  # 居中裁剪 224×224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet 归一化
])
```

## 第二步

- 准备模型。
- 这是抽象出来的组件部分。

```python 
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, down_sample=None, isShort=True, relu=nn.ReLU()):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.relu = relu
        self.down_sample = down_sample
        self.isShort = isShort

    def forward(self, x):
        identify = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.isShort:
            if self.down_sample:
                identify = self.down_sample(identify)
            out = out + identify
        out = self.relu(out)
        return out

```

- 这是模型整体部分，⚠️注意，这里使用了**Kaiming 初始化**，这样可以让模型更加稳定。

```python 
from torch import nn
from model.common import BasicBlock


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
```

## 第三步

- 训练模型
- 这里 优化器（**SGD + Momentum）**，是为了和 ResNet 论文保持一致。
- 使用了 **StepLR** 是为了和 ResNet 论文保持一致，论文是[30,60,90]个epoch改变学习率。我是加了几个epoch。
- 数据增强，用了**Mixup**，而且只在前50个 epoch 生效。
- 还使用了**梯度裁剪**，max_norm = 3.0。
- 学历率方面，初始是0.1，确实很大的学历率。
- 损失函数是 **CrossEntropyLoss** ，而且我用了 label_smoothing。
- 我还用了随机数种子，可以更好的复现结果。

```python
import json
import os
import time

import torch
import tqdm
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import random
from config.nas_dev import getDev
from datas.load_data import load_imagenet_data
from model.resnet_18 import ResNetModel
from timm.data.mixup import Mixup


def evaluate(model, test_loader, device, loss_fn):
    model.eval()
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    test_loss = 0

    with torch.no_grad():
        for imgs, labels in tqdm.tqdm(test_loader, desc="Evaluating"):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)
            test_loss += loss.item()

            # 计算 Top-1 和 Top-5 准确率
            _, predicted_top1 = torch.max(outputs, 1)
            _, predicted_top5 = torch.topk(outputs, 5, dim=1)  # 取前 5 个预测结果

            correct_top1 += (predicted_top1 == labels).sum().item()
            correct_top5 += sum([labels[i] in predicted_top5[i] for i in range(labels.size(0))])

            total += labels.size(0)

    top1_accuracy = correct_top1 / total
    top5_accuracy = correct_top5 / total
    avg_loss = test_loss / len(test_loader)

    print(f"Test Accuracy: Top-1: {top1_accuracy * 100:.2f}%, Top-5: {top5_accuracy * 100:.2f}%")
    return top1_accuracy, top5_accuracy, avg_loss


def Run18(name="res_net_34"):
    seed = 777
    print("Random Seed: ", seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)  # 如果用 GPU
    torch.cuda.manual_seed_all(seed)  # 多 GPU 训练
    np.random.seed(seed)
    random.seed(seed)
    dev = getDev()
    # model = ResNetModel(number_cls=1000, layers=[2, 2, 2, 2]).to(dev)
    model = ResNetModel(number_cls=1000).to(dev)
    model.train()
    # 加载，模型
    # checkpoint_path = f"resnet34_epoch{60}.pth"
    # if os.path.exists(checkpoint_path):
    #     model.load_state_dict(torch.load(checkpoint_path,weights_only=True)["model_state_dict"])
    epochs = 150
    base_lr = 0.1  # ResNet 论文的设定（适用于 Batch Size=256）
    model = model.to(dev)
    # 优化器（SGD + Momentum）
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)

    # StepLR 代替 Cosine Annealing
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90, 100, 110], gamma=0.1)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    train_loader, test_loader = load_imagenet_data()

    # TensorBoard 记录器
    writer = SummaryWriter(log_dir=f"/root/tf-logs/{name}_time_{time.time()}")

    loss_list = []
    accuracy1_list = []
    accuracy5_list = []
    test_loss_list = []

    for epoch in range(epochs):
        datas_loader = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        epoch_loss = 0
        model.train()
        mixup_alpha = max(0, 0.2 * (1 - epoch / 50))
        cutmix_alpha = max(0, 1.0 * (1 - epoch / 50))
        prob = max(0, 0.5 * (1 - epoch / 50))

        mixup_fn = Mixup(
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            prob=prob,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=0.1
        )
        for step, datas in enumerate(datas_loader):
            img, label = datas
            img, label = img.to(dev), label.to(dev)
            img, label = mixup_fn(img, label)  # 直接在数据加载时应用 Mixup / CutMix
            optimizer.zero_grad()
            out = model(img)
            loss = loss_fn(out, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            loss_list.append(loss.item())
            epoch_loss += loss.item()
            datas_loader.set_postfix({"Loss": f"{loss.item():.6f}"}, refresh=True)

            # 记录 loss 到 TensorBoard
            writer.add_scalar("Train/Loss", loss.item(), epoch * len(train_loader) + step)

        top1_accuracy, top5_accuracy, test_loss = evaluate(model, test_loader, dev, loss_fn)
        accuracy1_list.append(top1_accuracy)
        accuracy5_list.append(top5_accuracy)
        test_loss_list.append(test_loss)

        print(f"Epoch {epoch + 1}: Top-1 Accuracy: {top1_accuracy * 100:.2f}% | "
              f"Top-5 Accuracy: {top5_accuracy * 100:.2f}% | Test Loss: {test_loss:.6f}")

        # 记录到 TensorBoard
        writer.add_scalar("Test/Top-1 Accuracy", top1_accuracy, epoch)
        writer.add_scalar("Test/Top-5 Accuracy", top5_accuracy, epoch)
        writer.add_scalar("Test/Loss", test_loss, epoch)
        writer.add_scalar("Learning Rate", scheduler.get_last_lr()[0], epoch)

        # 更新学习率
        scheduler.step()
        #
        if epoch in [30, 60, 90, 100, 110]:
            checkpoint_path = f"resnet34_epoch{epoch}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Model saved at epoch {epoch}: {checkpoint_path}")

            # 记录到 TensorBoard
            writer.add_scalar("Checkpoint/Epoch", epoch, epoch)
            writer.add_scalar("Checkpoint/Accuracy 1", top1_accuracy, epoch)
            writer.add_scalar("Checkpoint/Accuracy 5", top5_accuracy, epoch)
            writer.add_scalar("Checkpoint/Loss", test_loss, epoch)

    writer.close()

    # 训练结束后保存模型
    os.makedirs("checkpoint", exist_ok=True)
    torch.save(model.state_dict(), "checkpoint/resnet_34.pth")

    # 保存 loss 和 accuracy 数据
    with open(f"checkpoint/{name}_loss.json", "w") as loss_json_file:
        json.dump(loss_list, loss_json_file, indent=4)
    with open(f"checkpoint/{name}_acc1.json", "w") as acc_json_file1:
        json.dump(accuracy1_list, acc_json_file1, indent=4)
    with open(f"checkpoint/{name}_acc5.json", "w") as acc_json_file5:
        json.dump(accuracy5_list, acc_json_file5, indent=4)
    with open(f"checkpoint/{name}_test_loss.json", "w") as test_loss_json_file:
        json.dump(test_loss_list, test_loss_json_file, indent=4)


if __name__ == '__main__':
    Run18()

```

# 写在最后

- 我在训练时，使用了gpt，很多点子都是GPT想的，效果不错，不过有时候，GPT也发昏，所以还是要读原论文，要不很多细节是不清楚的，训练时也会有迷糊。
- 每个epoch，是32分钟左右。
- 一天后，就能出结果。
- Epoch 87: Top-1 Accuracy: 75.41% | Top-5 Accuracy: 92.54% | Test Loss: 1.904041
- 这是写文章时，最新的结果。
- 每次学习率骤降，都会引发准确率飙升。但是不要很频繁的让学习率骤降。