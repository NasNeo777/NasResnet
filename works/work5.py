import json
import os
import time
import torch
import tqdm
from torch import optim, nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import random
from config.nas_dev import getDev
from datas.load_data import load_imagenet_data
from model.resnet_18 import ResNetModel
from timm.data.mixup import Mixup

mixup_fn = Mixup(
    mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5, switch_prob=0.5,
    mode="batch", label_smoothing=0.1
)


def evaluate(model, test_loader, device, loss_fn):
    model.eval()
    correct_top1, correct_top5, total, test_loss = 0, 0, 0, 0

    with torch.no_grad():
        for imgs, labels in tqdm.tqdm(test_loader, desc="Evaluating"):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)
            test_loss += loss.item()

            _, predicted_top1 = torch.max(outputs, 1)
            _, predicted_top5 = torch.topk(outputs, 5, dim=1)

            correct_top1 += (predicted_top1 == labels).sum().item()
            correct_top5 += sum([labels[i] in predicted_top5[i] for i in range(labels.size(0))])

            total += labels.size(0)

    return correct_top1 / total, correct_top5 / total, test_loss / len(test_loader)


def Run18(name="resnet_34"):
    seed = 777
    print("Random Seed: ", seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = getDev()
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

    writer = SummaryWriter(log_dir=f"/root/tf-logs/{name}_time_{time.time()}")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for imgs, labels in tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            imgs, labels = imgs.to(dev), labels.to(dev)
            imgs, labels = mixup_fn(imgs, labels)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()

        top1_acc, top5_acc, test_loss = evaluate(model, test_loader, dev, loss_fn)

        writer.add_scalar("Train/Epoch_Loss", epoch_loss / len(train_loader), epoch)
        writer.add_scalar("Test/Top-1 Accuracy", top1_acc, epoch)
        writer.add_scalar("Test/Top-5 Accuracy", top5_acc, epoch)
        writer.add_scalar("Test/Loss", test_loss, epoch)
        writer.add_scalar("Learning Rate", scheduler.get_last_lr()[0], epoch)

        print(f"Epoch {epoch + 1}: Top-1 {top1_acc * 100:.2f}%, Top-5 {top5_acc * 100:.2f}%, Loss {test_loss:.4f}")

        if epoch % 30 == 0 or epoch == epochs - 1:
            checkpoint_path = f"models/{name}_epoch{epoch}.pth"
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)

    writer.close()


if __name__ == '__main__':
    Run18()
