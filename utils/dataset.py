import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(config):
    """
    获取训练和测试数据加载器
    """
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1), # 转为灰度单通道处理供AST使用
        transforms.Resize((config['data']['input_height'], config['data']['input_width'])), # Resize 到 AST 期望的输入尺寸
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.5], std=[0.5]) # 归一化
        transforms.Normalize(mean=[0.485], std=[0.229]) # 使用 ImageNet 预训练模型的归一化参数
    ])

    # 训练集
    train_dir = os.path.join(config['data']['root_dir'], 'train')
    train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)

    # 测试集
    test_dir = os.path.join(config['data']['root_dir'], 'test')
    test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

    # DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )

    return train_loader, test_loader