import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch

from sklearn.metrics import confusion_matrix
from torchvision.utils import make_grid


def plot_confusion_matrix(y_true, y_pred, class_names, save_dir, filename='confusion_matrix.png'):
    """
    绘制并保存混淆矩阵

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        class_names: 类别名称列表
        save_dir: 图片保存目录
        filename: 保存的文件名
    """
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 创建画布
    plt.figure(figsize=(14, 12))

    # 绘制热力图
    # fmt='d' 表示整数格式, cmap='Blues' 为蓝色系
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)

    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix - AST Model')
    plt.tight_layout()

    # 保存图片
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    plt.close()  # 关闭画布释放内存

    print(f"Confusion Matrix saved to {save_path}")


def plot_training_curves(history, save_dir, filename='training_curves.png'):
    """
    绘制训练/验证曲线

    Args:
        history: dict with keys 'train_loss', 'train_acc', 'val_acc' (lists per epoch)
        save_dir: where to save the image
    """
    epochs = range(1, len(history.get('train_loss', [])) + 1)

    plt.figure(figsize=(8, 6))
    if 'train_loss' in history:
        plt.plot(epochs, history['train_loss'], label='Train Loss', marker='o')
    if 'train_acc' in history:
        plt.plot(epochs, history['train_acc'], label='Train Acc', marker='o')
    if 'val_acc' in history:
        plt.plot(epochs, history['val_acc'], label='Val Acc', marker='o')

    plt.xlabel('Epoch')
    plt.grid(True)
    plt.legend()
    plt.title('Training Curves')
    plt.tight_layout()

    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    plt.close()
    print(f"Training curves saved to {save_path}")


def plot_sample_predictions(images, y_true, y_pred, class_names, save_dir, n=16, filename='sample_predictions.png'):
    """
    将若干样本的输入图像按网格显示，并在每张子图下方标注真实/预测标签。

    Args:
        images: tensor or numpy array of shape (N, C, H, W) or list of such; values in [0,1] or [-1,1]
        y_true, y_pred: lists or arrays of length N
        class_names: list of class name strings
        save_dir: output dir
        n: 最多展示的样本数
    """
    # Normalize inputs to [0,1] for visualization if necessary
    if hasattr(images, 'cpu'):
        imgs = images.detach().cpu()
    else:
        imgs = np.array(images)

    # If imgs is numpy and shape (N,H,W) expand channel
    if isinstance(imgs, np.ndarray):
        if imgs.ndim == 3:  # (N,H,W)
            imgs = np.expand_dims(imgs, 1)
        imgs = torch.from_numpy(imgs)

    # ensure tensor
    if not isinstance(imgs, torch.Tensor):
        imgs = torch.tensor(imgs)

    imgs = imgs[:n]
    N = imgs.shape[0]

    # if single channel, repeat to 3 for nicer display
    if imgs.shape[1] == 1:
        imgs_disp = imgs.repeat(1, 3, 1, 1)
    else:
        imgs_disp = imgs

    # scale to [0,1] if in [-1,1]
    if imgs_disp.min() < 0:
        imgs_disp = (imgs_disp - imgs_disp.min()) / (imgs_disp.max() - imgs_disp.min() + 1e-8)

    grid = make_grid(imgs_disp, nrow=int(np.sqrt(N)), normalize=False)
    np_grid = grid.permute(1, 2, 0).numpy()

    plt.figure(figsize=(8, 8))
    plt.imshow(np_grid)
    plt.axis('off')

    # add labels below the image by building a legend-like text
    # We'll create a caption with each sample index: true->pred
    captions = []
    for i in range(N):
        t = class_names[y_true[i]] if (y_true is not None and len(class_names) > int(y_true[i])) else str(y_true[i])
        p = class_names[y_pred[i]] if (y_pred is not None and len(class_names) > int(y_pred[i])) else str(y_pred[i])
        captions.append(f"{i}: {t} -> {p}")

    caption_text = "   " .join(captions)
    plt.gcf().text(0.01, 0.01, caption_text, fontsize=8)

    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Sample predictions saved to {save_path}")
