import os
from torch.utils.data import Dataset
import torch
import torchvision
from torch.utils.data import random_split
from torchvision import transforms
from PIL import Image
from torchvision.transforms.autoaugment import AutoAugment, AutoAugmentPolicy

class ImageNetValDataset(Dataset):
    def __init__(self, val_dir, meta_path, transform=None):
        """
        初始化数据集
        :param val_dir: 验证集图片的目录
        :param meta_path: 标签的元数据路径（meta.mat）
        :param transform: 预处理操作
        """
        self.val_dir = val_dir
        self.transform = transform
        self.meta_path = meta_path
        self.map_path = "save_map.txt"

        # 加载 meta.mat 文件，读取分类标签信息

        # 获取所有验证集图片路径，并设置标签
        self.image_paths = sorted(
            [os.path.join(val_dir, fname) for fname in os.listdir(val_dir) if fname.endswith('.JPEG')])
        self.labels = self._load_labels()

    def _load_labels(self):
        """
        加载验证集的标签
        """
        # 通常 ImageNet 验证集的标签是从 1 开始的，加载标签并减去 1 使其从 0 开始
        label_file_path = os.path.join(os.path.dirname(self.meta_path), "ILSVRC2012_validation_ground_truth.txt")
        with open(label_file_path, 'r') as f:
            labels = [line.strip() for line in f]
        with open(self.map_path, 'r') as f:
            lines = [line.strip() for line in f]
        tran_map = {}
        for line in lines:
            key, value = line.split()
            tran_map[key] = value
        result = []
        for label in labels:
            tv = tran_map[label]
            result.append(int(tv))
        return result

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        获取索引对应的图片和标签
        """
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # 加载图片
        image = Image.open(img_path).convert('RGB')

        # 应用变换
        if self.transform:
            image = self.transform(image)

        return image, label


class ImageNetTrainDataset(Dataset):
    def __init__(self, train_dir, transform=None, length=None):
        """
        初始化数据集
        """
        self.train_dir = train_dir
        self.length = length
        self.transform = transform
        self.label_map = "label_map.txt"
        self.map_path = "map.txt"
        self.save_map = "save_map.txt"
        self._load_image_paths()
        self._load_labels()

    def _load_labels(self):
        """
        加载验证集的标签
        """
        self.labels = []
        if os.path.exists(self.label_map):
            with open(self.label_map, 'r') as f:
                lines = [line.strip() for line in f]
            label_map = {}
            for line in lines:
                key, value = line.split()
                label_map[key] = value
            for image_path in self.image_paths:
                label = image_path.split('/')[-2]
                self.labels.append(int(label_map[label]))
            return
        with open(self.map_path, 'r') as f:
            lines = [line.strip() for line in f]
        tran_map = {}
        for line in lines:
            key, value = line.split()
            tran_map[value] = key
        cache_tvs = []
        save_map = {}
        label_map = {}
        print("image_paths", len(self.image_paths), flush=True)
        for image_path in self.image_paths:
            label = image_path.split('/')[-2]
            tv = tran_map[label]
            cache_tvs.append(tv)
            cache_tvs = sorted(list(set(cache_tvs)))
        for image_path in self.image_paths:
            label = image_path.split('/')[-2]
            tv = tran_map[label]
            res = int(cache_tvs.index(tv))
            save_map[tv] = res
            self.labels.append(res)
            label_map[label] = res
        print(len(cache_tvs), flush=True)
        print("save_map", len(save_map), flush=True)
        with open(self.save_map, 'w') as f:
            for key, value in save_map.items():
                f.write(f"{key} {value}\n")
        with open(self.label_map, 'w') as f:
            for key, value in label_map.items():
                f.write(f"{key} {value}\n")

    def _load_image_paths(self, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
        # self.image_paths
        self.image_paths = []
        # 遍历目录
        for root, _, files in os.walk(self.train_dir):
            for file in files:
                # 检查文件扩展名是否是图片
                if file.lower().endswith(extensions):
                    # 获取图片完整路径并添加到列表
                    self.image_paths.append(os.path.join(root, file))

    def __len__(self):
        if self.length is None:
            return len(self.image_paths)
        else:
            return int(len(self.image_paths) / self.length)

    def __getitem__(self, idx):
        """
        获取索引对应的图片和标签
        """
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # 加载图片
        image = Image.open(img_path).convert('RGB')

        # 应用变换
        if self.transform:
            image = self.transform(image)

        return image, label


# 用torch加载MNIST数据集（直接交给GPT）
def load_MNIST_data(root='/root/autodl-tmp', batch_size=64, download=True, resize=(32, 32)):
    # 定义数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(resize),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载训练集
    trainset = torchvision.datasets.MNIST(root=root, train=True, download=download, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    # 加载测试集
    testset = torchvision.datasets.MNIST(root=root, train=False, download=download, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    return trainloader, testloader


def load_cf_data(root='/root/autodl-tmp', batch_size=64, resize=(32, 32)):
    # 定义数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(resize),
    ])

    # 加载训练集
    cifar10_train = torchvision.datasets.CIFAR10(root=root, train=True, download=True,
                                                 transform=transform)
    cifar10_test = torchvision.datasets.CIFAR10(root=root, train=False, download=True,
                                                transform=transform)
    trainloader = torch.utils.data.DataLoader(cifar10_train, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(cifar10_test, batch_size=batch_size, shuffle=False, num_workers=2)

    return trainloader, testloader


def load_imagenet100_data(batch_size=64, resize=(224, 224), data_dir='/root/autodl-tmp/imagenet100', val_split=0.2):
    # 定义数据预处理
    transform = transforms.Compose([
        transforms.Resize(resize),
        transforms.ToTensor(),
    ])

    # 加载数据集
    full_dataset = torchvision.datasets.ImageFolder(root=f'{data_dir}', transform=transform)

    # 计算验证集大小
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size

    # 先打乱并分割数据集为训练集和验证集
    trainset, valset = random_split(full_dataset, [train_size, val_size])

    # 创建数据加载器
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4)
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=4)

    return trainloader, valloader


def load_imagenet_data(batch_size=256, resize=(224, 224), data_dir='/root/autodl-tmp/imagenet', val_split=0.05):
    # 定义数据预处理
    transform = transforms.Compose([
        transforms.RandomResizedCrop(resize),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        AutoAugment(policy=AutoAugmentPolicy.ImageNet),  # 增强策略
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)  # 加入随机擦除
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),  # 调整短边 256
        transforms.CenterCrop(224),  # 居中裁剪 224×224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet 归一化
    ])
    trainset = torchvision.datasets.ImageFolder(root=f'{data_dir}/train', transform=transform)
    valset = torchvision.datasets.ImageFolder(root=f'{data_dir}/val', transform=test_transform)

    # 创建数据加载器
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4)
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=4)

    return trainloader, valloader


def load_imagenet1000_data(batch_size=256, resize=(224, 224), data_dir='/root/autodl-tmp/imagenet/train',
                           val_dir='/root/autodl-tmp/imagenet/val',
                           meta_path='/root/autodl-tmp/imagenet/ILSVRC2012_devkit_t12/data/meta.mat',
                           val_split=0.05):
    # 定义数据预处理
    transform = transforms.Compose([
        transforms.Resize(resize),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        transforms.CenterCrop(224),
    ])

    # 加载数据集
    full_dataset = ImageNetTrainDataset(data_dir, transform=transform)
    # 创建数据加载器
    trainloader = torch.utils.data.DataLoader(full_dataset, batch_size=batch_size, shuffle=True, num_workers=8)

    # gpt  把 valset 加载为val_dir里的数据  标签从meta_path里加载
    val_dataset = ImageNetValDataset(val_dir=val_dir, meta_path=meta_path, transform=transform)
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8)

    return trainloader, valloader


def load_imagenet1000_data_by_mgpu(rank, batch_size=256, resize=(224, 224), data_dir='/root/autodl-tmp/imagenet/train',
                                   val_dir='/root/autodl-tmp/imagenet/val',
                                   meta_path='/root/autodl-tmp/imagenet/ILSVRC2012_devkit_t12/data/meta.mat'):
    # 定义数据预处理
    transform = transforms.Compose([

        transforms.Resize(resize),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        transforms.CenterCrop(224),
    ])

    # 加载数据集
    full_dataset = ImageNetTrainDataset(data_dir, transform=transform)
    test_dataset = ImageNetTrainDataset(data_dir, transform=transform, length=44)
    # 创建数据加载器
    trainSampler = torch.utils.data.distributed.DistributedSampler(full_dataset, rank=rank)

    val_dataset = ImageNetValDataset(val_dir=val_dir, meta_path=meta_path, transform=transform)
    trainloader = torch.utils.data.DataLoader(full_dataset, batch_size=batch_size, num_workers=8,
                                              sampler=trainSampler)
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, num_workers=8)
    test_dataset = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, num_workers=8)
    return trainloader, valloader, test_dataset


def main():
    trainloader, testloader = load_MNIST_data()

    print("训练集大小：", len(trainloader.dataset))

    print("测试集大小：", len(testloader.dataset))
    # 训练集大小： 60000
    # 测试集大小： 10000


if __name__ == '__main__':
    main()
