import json
import os
import time

import torch
import tqdm
from torch import optim, nn
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from matplotlib import pyplot as plt
import numpy as np
import random
from config.nas_dev import getDev
from datas.load_data import load_imagenet_data
from model.resnet_18 import ResNetModel
from timm.data.mixup import Mixup

mixup_fn = Mixup(
    mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5, switch_prob=0.7,
    mode="batch", label_smoothing=0.1
)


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
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.1)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    train_loader, test_loader = load_imagenet_data()

    # TensorBoard 记录器
    writer = SummaryWriter(log_dir=f"/root/tf-logs/{name}{time.time()}")

    loss_list = []
    accuracy1_list = []
    accuracy5_list = []
    test_loss_list = []

    for epoch in range(epochs):
        datas_loader = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        epoch_loss = 0

        scaler = torch.cuda.amp.GradScaler()  # 在epoch循环之前定义一次即可

        for step, datas in enumerate(datas_loader):
            img, label = datas
            img, label = img.to(dev), label.to(dev)
            img, label = mixup_fn(img, label)  # Mixup / CutMix增强

            optimizer.zero_grad()

            # 使用FP16混合精度训练
            with torch.cuda.amp.autocast():
                out = model(img)
                loss = loss_fn(out, label)

            scaler.scale(loss).backward()

            # 如果需要梯度裁剪，放在scaler.step之前
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            loss_list.append(loss.item())
            epoch_loss += loss.item()
            datas_loader.set_postfix({"Loss": f"{loss.item():.6f}"}, refresh=True)

            # TensorBoard记录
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
        if epoch in [30, 60, 90]:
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
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/resnet_34.pth")

    # 保存 loss 和 accuracy 数据
    with open(f"models/{name}_loss.json", "w") as loss_json_file:
        json.dump(loss_list, loss_json_file, indent=4)
    with open(f"models/{name}_acc1.json", "w") as acc_json_file1:
        json.dump(accuracy1_list, acc_json_file1, indent=4)
    with open(f"models/{name}_acc5.json", "w") as acc_json_file5:
        json.dump(accuracy5_list, acc_json_file5, indent=4)
    with open(f"models/{name}_test_loss.json", "w") as test_loss_json_file:
        json.dump(test_loss_list, test_loss_json_file, indent=4)


if __name__ == '__main__':
    Run18()
