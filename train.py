import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


from utils.general import load_config, ensure_dir
from utils.dataset import get_dataloaders
from models.ast_model import ASTClassifier


def train():
    config = load_config('configs/ast_config.yaml')

    device = torch.device(config['train']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    save_dir = config['train']['save_dir']
    ensure_dir(save_dir)

    print("Loading data...")
    train_loader, test_loader = get_dataloaders(config)
    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    print(f"Initializing AST Model: {config['model']['name']}...")
    model = ASTClassifier(config).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=float(config['train']['learning_rate']))
    criterion = nn.CrossEntropyLoss()

    epochs = config['train']['epochs']
    best_acc = 0.0

    print("Start Training...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            # 清空梯度
            optimizer.zero_grad()
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            # 反向传播与优化
            loss.backward()
            optimizer.step()
            # 统计
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            # 更新进度条显示的 loss
            loop.set_postfix(loss=loss.item())

        # 计算训练集精度
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)

        # 在测试集上评估
        model.eval()
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()

        test_acc = 100 * test_correct / test_total

        print(f"Epoch {epoch + 1} Result: "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Test Acc: {test_acc:.2f}%")

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(save_dir, 'best_ast_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"New best model saved to {save_path}")

    print("Training Complete.")


if __name__ == '__main__':
    train()