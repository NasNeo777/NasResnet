import json
import os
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


def evaluate(model, test_loader, device, loss_fn):
    model.eval()
    correct = 0
    total = 0
    test_loss = 0

    with torch.no_grad():
        for imgs, labels in tqdm.tqdm(test_loader, desc="Evaluating"):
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


def Run18(name="res_net_18"):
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
    # if os.path.exists("models/work3.pth"):
    #     model.load_state_dict(torch.load("models/work3.pth"))
    epochs = 150
    warmup_epochs = 10
    base_lr = 0.1  # ResNet 论文的设定（适用于 Batch Size=256）
    batch_size = 128  # 修改成你实际的 Batch Size
    adjusted_lr = base_lr * (batch_size / 256)  # 按比例调整学习率

    # 优化器（SGD + Momentum）
    optimizer = optim.SGD(model.parameters(), lr=adjusted_lr, momentum=0.9, weight_decay=1e-4 )

    # StepLR 代替 Cosine Annealing
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.1)

    loss_fn = nn.CrossEntropyLoss()

    train_loader, test_loader = load_imagenet_data()

    # TensorBoard 记录器
    writer = SummaryWriter(log_dir=f"/root/tf-logs/{name}")

    loss_list = []
    accuracy_list = []
    test_loss_list = []

    for epoch in range(epochs):
        datas_loader = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        epoch_loss = 0

        for step, datas in enumerate(datas_loader):
            img, label = datas
            img, label = img.to(dev), label.to(dev)

            optimizer.zero_grad()
            out = model(img)
            loss = loss_fn(out, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_list.append(loss.item())
            epoch_loss += loss.item()
            datas_loader.set_postfix({"Loss": f"{loss.item():.6f}"}, refresh=True)

            # 记录 loss 到 TensorBoard
            writer.add_scalar("Train/Loss", loss.item(), epoch * len(train_loader) + step)

        accuracy, test_loss = evaluate(model, test_loader, dev, loss_fn)
        accuracy_list.append(accuracy)
        test_loss_list.append(test_loss)

        print(f"Epoch {epoch + 1}: Test Accuracy: {accuracy * 100:.2f}% | Test Loss: {test_loss:.6f}")

        # 记录准确率和测试损失到 TensorBoard
        writer.add_scalar("Test/Accuracy", accuracy, epoch)
        writer.add_scalar("Test/Loss", test_loss, epoch)
        writer.add_scalar("Learning Rate", scheduler.get_last_lr()[0], epoch)

        # 更新学习率
        scheduler.step()
         # 保存模型（在 30, 60, 90 轮次）
        if epoch in [30, 60, 90,120,150]:
            checkpoint_path = f"resnet34_epoch{epoch}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": test_loss,
                "accuracy": accuracy
            }, checkpoint_path)
            print(f"Model saved at epoch {epoch}: {checkpoint_path}")

            # 记录到 TensorBoard
            writer.add_scalar("Checkpoint/Epoch", epoch, epoch)
            writer.add_scalar("Checkpoint/Accuracy", accuracy, epoch)
            writer.add_scalar("Checkpoint/Loss", test_loss, epoch)

    writer.close()

    # 训练结束后保存模型
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/resnet_34.pth")

    # 保存 loss 和 accuracy 数据
    with open(f"models/{name}_loss.json", "w") as loss_json_file:
        json.dump(loss_list, loss_json_file, indent=4)
    with open(f"models/{name}_acc.json", "w") as acc_json_file:
        json.dump(accuracy_list, acc_json_file, indent=4)
    with open(f"models/{name}_test_loss.json", "w") as test_loss_json_file:
        json.dump(test_loss_list, test_loss_json_file, indent=4)


if __name__ == '__main__':
    Run18()
