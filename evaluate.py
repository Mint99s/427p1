import torch
import torch.nn as nn
import numpy as np
import os
import sys
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_loader import get_data_loaders
from src.models.model import FashionCNN, load_model
from src.utils.font_config import set_matplotlib_style

def evaluate_model(model, test_loader, criterion, device, classes):
    """
    在测试集上评估模型性能
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    running_loss = 0.0
    
    start_time = time.time()
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    inference_time = time.time() - start_time
    
    test_loss = running_loss / len(test_loader.dataset)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    correct = (all_preds == all_labels).sum()
    total = len(all_labels)
    accuracy = 100.0 * correct / total
    
    per_class_acc = {}
    for i, class_name in enumerate(classes):
        class_mask = all_labels == i
        class_correct = (all_preds[class_mask] == all_labels[class_mask]).sum()
        class_total = class_mask.sum()
        if class_total > 0:
            per_class_acc[class_name] = 100.0 * class_correct / class_total
        else:
            per_class_acc[class_name] = 0.0
    
    results = {
        'test_loss': test_loss,
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'per_class_accuracy': per_class_acc,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'inference_time': inference_time,
        'samples_per_second': total / inference_time if inference_time > 0 else 0
    }
    
    return results

def print_detailed_metrics(results, classes):
    """
    打印详细的评估指标
    """
    print("\n" + "="*50)
    print("评估结果摘要")
    print("="*50)
    
    print(f"\n整体性能:")
    print(f"  测试损失: {results['test_loss']:.4f}")
    print(f"  准确率: {results['accuracy']:.2f}%")
    print(f"  正确预测: {results['correct']} / {results['total']}")
    print(f"  推理时间: {results['inference_time']:.2f}s")
    print(f"  推理速度: {results['samples_per_second']:.2f} 样本/秒")
    
    print(f"\n各类别准确率:")
    print("-" * 40)
    for class_name, acc in results['per_class_accuracy'].items():
        print(f"  {class_name:15s}: {acc:.2f}%")
    
    print("\n" + "="*50)
    print("详细分类报告")
    print("="*50)
    
    report = classification_report(
        results['labels'],
        results['predictions'],
        target_names=classes,
        digits=4
    )
    print(report)

def plot_confusion_matrix(results, classes, save_path=None):
    """
    绘制并保存混淆矩阵
    """
    set_matplotlib_style()
    
    cm = confusion_matrix(results['labels'], results['predictions'])
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes
    )
    
    plt.title('混淆矩阵', fontsize=16)
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")
    
    plt.close()

def plot_per_class_accuracy(results, classes, save_path=None):
    """
    绘制各类别准确率柱状图
    """
    set_matplotlib_style()
    
    accuracies = [results['per_class_accuracy'][cls] for cls in classes]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(classes, accuracies, color='steelblue', edgecolor='navy')
    
    for bar, acc in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5,
            f'{acc:.1f}%',
            ha='center',
            va='bottom',
            fontsize=9
        )
    
    plt.title('各类别准确率', fontsize=16)
    plt.xlabel('类别', fontsize=12)
    plt.ylabel('准确率 (%)', fontsize=12)
    plt.ylim(0, 105)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"类别准确率图已保存到: {save_path}")
    
    plt.close()

def main(model_path='./models/best_model.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    print("\n" + "="*50)
    print("加载数据集...")
    _, _, test_loader, classes = get_data_loaders(batch_size=64)
    
    print("\n" + "="*50)
    print("加载模型...")
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 train.py 训练模型")
        return
    
    model = FashionCNN(num_classes=len(classes))
    model, _, _, _, _ = load_model(model_path, model, device=device)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    print("\n" + "="*50)
    print("开始评估...")
    
    results = evaluate_model(model, test_loader, criterion, device, classes)
    
    print_detailed_metrics(results, classes)
    
    output_dir = './models'
    os.makedirs(output_dir, exist_ok=True)
    
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(results, classes, cm_path)
    
    acc_path = os.path.join(output_dir, 'per_class_accuracy.png')
    plot_per_class_accuracy(results, classes, acc_path)
    
    import json
    results_file = os.path.join(output_dir, 'evaluation_results.json')
    serializable_results = {
        'test_loss': float(results['test_loss']),
        'accuracy': float(results['accuracy']),
        'correct': int(results['correct']),
        'total': int(results['total']),
        'per_class_accuracy': {k: float(v) for k, v in results['per_class_accuracy'].items()},
        'inference_time': float(results['inference_time']),
        'samples_per_second': float(results['samples_per_second'])
    }
    
    with open(results_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    print(f"\n评估结果已保存到: {results_file}")
    
    print("\n" + "="*50)
    print("评估完成!")
    print("="*50)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='评估Fashion-MNIST分类模型')
    parser.add_argument('--model_path', type=str, default='./models/best_model.pth',
                        help='模型文件路径 (default: ./models/best_model.pth)')
    args = parser.parse_args()
    
    main(args.model_path)
