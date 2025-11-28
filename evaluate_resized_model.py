import os
import torch
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from utils.dataset import get_dataloaders
from utils.general import load_config, ensure_dir
from utils.visualization import plot_confusion_matrix
from models.ast_model import ASTClassifier, ResizedASTClassifier


def evaluate():
    config = load_config('configs/ast_config.yaml')
    device = torch.device(config['train']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    log_dir = config['train']['save_dir']
    ensure_dir(log_dir)

    vis_dir = os.path.join(os.getcwd(), 'outputs')
    ensure_dir(vis_dir)

    print("Loading test data...")
    _, test_loader = get_dataloaders(config) # 只需要测试集
    class_names = test_loader.dataset.classes
    print(f"Classes: {class_names}")

    # 初始化模型并加载权重
    print("Initializing Model...")
    model = ASTClassifier(config).to(device)

    checkpoint_path = os.path.join(log_dir, 'best_resized_ast_model.pth')
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")

    # 评估
    model.eval()
    y_true = []
    y_pred = []

    print("Starting evaluation...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.numpy())
            y_pred.extend(predicted.cpu().numpy())

    # 计算指标
    acc = accuracy_score(y_true, y_pred)
    print(f"\nTotal Accuracy: {acc * 100:.2f}%")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\nClassification Report:")
    print(report)

    # 保存文本报告
    with open(os.path.join(vis_dir, 'evaluation_report.txt'), 'w') as f:
        f.write(f"Total Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)

    # 绘制混淆矩阵
    print("Plotting Confusion Matrix...")
    plot_confusion_matrix(y_true, y_pred, class_names, vis_dir)


if __name__ == '__main__':
    evaluate()