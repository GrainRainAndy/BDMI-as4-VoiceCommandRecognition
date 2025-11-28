import os
import torch
import torch.nn as nn
import torch.optim as optim
from contextlib import nullcontext
# AMP
# 本文件中AMP的使用参考了ChatGPT的建议
from torch.cuda.amp import autocast, GradScaler


from utils.general import load_config, ensure_dir
from utils.dataset import get_dataloaders
from models.ast_model import ASTClassifier, ResizedASTClassifier
from utils.visualization import plot_training_curves, plot_confusion_matrix, plot_sample_predictions


def train():
    config = load_config('configs/resized_ast_config.yaml')

    device = torch.device(config['train']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    save_dir = config['train']['save_dir']
    ensure_dir(save_dir)

    print("Loading data...")
    train_loader, test_loader = get_dataloaders(config)
    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    class_names = train_loader.dataset.classes if hasattr(train_loader.dataset, 'classes') else None

    print(f"Initializing AST Model: {config['model']['name']}...")
    model = ResizedASTClassifier(config).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=float(config['train']['learning_rate']))
    criterion = nn.CrossEntropyLoss()

    # 启用 AMP 与 scaler
    use_amp = config['train'].get('use_amp', False)
    scaler = GradScaler() if (device.type == 'cuda' and use_amp) else None

    single_epoch = config['train'].get('single_epoch', False)
    if single_epoch:
        print("single_epoch mode enabled in config: overriding epochs -> 1 for a quick run.")
        epochs = 1
    else:
        epochs = config['train']['epochs']

    best_acc = 0.0

    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

    y_true = []
    y_pred = []

    print("Start Training...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            # 前向传播（在 autocast 上下文中当启用 AMP）
            if scaler is not None:
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                # 反向传播与优化（使用 scaler）
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            batch_loss = loss.item()
            _, predicted = torch.max(outputs.data, 1)
            batch_correct = int(torch.eq(predicted, labels).sum().item())
            batch_total = labels.size(0)
            batch_acc = 100.0 * batch_correct / batch_total

            train_loss += batch_loss
            train_total += batch_total
            train_correct += batch_correct

            print(f"Epoch {epoch + 1}/{epochs} | Batch {batch_idx + 1}/{len(train_loader)} | "
                  f"Loss: {batch_loss:.4f} | Batch Acc: {batch_acc:.2f}% | "
                  f"Cumulative Train Acc: {100.0 * train_correct / train_total:.2f}%")

        # 计算训练集精度与平均 loss
        train_acc = 100 * train_correct / train_total if train_total > 0 else 0.0
        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0.0

        # 验证/测试循环
        model.eval()
        test_correct = 0
        test_total = 0
        y_true = []
        y_pred = []

        # 当启用 AMP 时，在验证阶段用 autocast(), 否则使用 nullcontext()
        val_ctx = autocast() if scaler is not None else nullcontext()

        with torch.no_grad():
            with val_ctx:
                for i, (images, labels) in enumerate(test_loader):
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)

                    test_total += labels.size(0)
                    test_correct += int(torch.eq(predicted, labels).sum().item())

        test_acc = 100 * test_correct / test_total if test_total > 0 else 0.0

        print(f"Epoch {epoch + 1} Result: "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Test Acc: {test_acc:.2f}%")

        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(save_dir, 'best_resized_ast_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"New best model saved to {save_path}")

    print("Training Complete.")

    # --- 可视化输出 ---
    try:
        vis_dir = os.path.join(os.getcwd(), 'outputs')
        ensure_dir(vis_dir)

        # 输出训练曲线
        print('Saving training curves...')
        plot_training_curves(history, vis_dir)

        # 输出混淆矩阵
        if class_names is not None and len(y_true) > 0:
            print('Saving confusion matrix...')
            plot_confusion_matrix(y_true, y_pred, class_names, vis_dir)

    except Exception as e:
        print('Visualization failed:', e)


if __name__ == '__main__':
    train()