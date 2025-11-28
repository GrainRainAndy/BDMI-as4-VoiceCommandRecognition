import os
import argparse
import csv
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report

from utils.general import load_config, ensure_dir
from utils.visualization import plot_sample_predictions
from models.ast_model import ASTClassifier, ResizedASTClassifier


def build_transform(config):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((config['data']['input_height'], config['data']['input_width'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229]) # 使用 ImageNet 预训练模型的归一化参数
    ])


def inference(
    config_path='configs/ast_config.yaml',
    checkpoint=None,
    input_dir=None,
    batch_size=None,
    device=None,
    save_samples=True,
    topk=1,
    max_samples_for_vis=16,
    output_csv=None,
    model_type='standard',
):
    if config_path is None:
        config_path = 'configs/resized_ast_config.yaml' if model_type == 'resized' else 'configs/ast_config.yaml'

    config = load_config(config_path)

    if input_dir is None:
        input_dir = os.path.join(config['data']['root_dir'], 'test')

    # default checkpoint
    if checkpoint is None:
        if model_type == 'resized':
            checkpoint = os.path.join(config['train'].get('save_dir', 'checkpoints'), 'best_resized_ast_model.pth')
        else:
            checkpoint = os.path.join(config['train'].get('save_dir', 'checkpoints'), '2epochs_ast_model.pth')

    if batch_size is None:
        batch_size = config['data'].get('batch_size', 16)
    if device is None:
        device = torch.device(config['train']['device'] if torch.cuda.is_available() else 'cpu')
    if output_csv is None:
        output_csv = os.path.join(os.getcwd(), 'outputs', f'predictions_{model_type}.csv')

    ensure_dir(os.path.dirname(output_csv))
    vis_dir = os.path.join(os.getcwd(), 'outputs')
    ensure_dir(vis_dir)

    print('Using device:', device)
    print('Loading dataset from:', input_dir)
    print('Model type:', model_type)
    print('Config path:', config_path)
    print('Checkpoint:', checkpoint)

    transform = build_transform(config)

    dataset = datasets.ImageFolder(root=input_dir, transform=transform)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                             num_workers=config['data'].get('num_workers', 4), pin_memory=True)

    class_names = dataset.classes
    num_classes = len(class_names)
    print(f'Found {len(dataset)} images, {num_classes} classes')

    # choose model class
    if model_type == 'resized':
        model = ResizedASTClassifier(config).to(device)
    else:
        model = ASTClassifier(config).to(device)

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    results = []
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch_images, batch_labels in data_loader:
            batch_images = batch_images.to(device)
            outputs = model(batch_images)  # logits
            probs = F.softmax(outputs, dim=1)
            topk_vals, topk_idx = torch.topk(probs, k=topk, dim=1)

            top1_idx = topk_idx[:, 0].cpu().numpy()
            top1_val = topk_vals[:, 0].cpu().numpy()

            for i in range(batch_images.size(0)):
                global_index = len(results)
                filepath, _ = dataset.samples[global_index]
                pred_idx = int(top1_idx[i])
                pred_name = class_names[pred_idx]
                score = float(top1_val[i])
                true_idx = int(batch_labels[i].item())
                results.append({'filepath': filepath, 'true': true_idx, 'pred': pred_idx, 'pred_name': pred_name, 'score': score})

            y_true.extend(batch_labels.numpy().tolist())
            y_pred.extend(top1_idx.tolist())


    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['filepath', 'true', 'pred', 'pred_name', 'score']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print('Predictions saved to', output_csv)

    if len(y_true) == len(y_pred) and len(y_true) > 0:
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
        print(f'Accuracy: {acc * 100:.2f}%')
        with open(os.path.join(vis_dir, f'inference_report_{model_type}.txt'), 'w', encoding='utf-8') as f:
            f.write(f'Accuracy: {acc * 100:.2f}%\n\n')
            f.write(report)
        print('Inference report saved to', os.path.join(vis_dir, f'inference_report_{model_type}.txt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference script for AST spectrogram classifier')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--input_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--topk', type=int, default=1)
    parser.add_argument('--model-type', type=str, choices=['standard', 'resized'], default='resized', help='Choose model: standard or resized')
    args = parser.parse_args()

    inference(config_path=args.config, checkpoint=args.checkpoint, input_dir=args.input_dir,
          batch_size=args.batch_size, device=torch.device(args.device) if args.device else None,
          topk=args.topk, model_type=args.model_type)

