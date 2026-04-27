import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
from PIL import Image
import matplotlib.pyplot as plt
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_loader import get_single_image_transform, get_data_loaders
from src.models.model import FashionCNN, load_model
from src.utils.font_config import set_matplotlib_style

CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

CLASS_COLORS = {
    'T-shirt/top': '#FF6B6B',
    'Trouser': '#4ECDC4',
    'Pullover': '#45B7D1',
    'Dress': '#96CEB4',
    'Coat': '#FFEAA7',
    'Sandal': '#DDA0DD',
    'Shirt': '#98D8C8',
    'Sneaker': '#F7DC6F',
    'Bag': '#BB8FCE',
    'Ankle boot': '#85C1E9'
}

def load_image(image_path):
    """
    从文件加载图像
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像文件不存在: {image_path}")
    
    img = Image.open(image_path).convert('L')
    return img

def preprocess_image(image, transform=None):
    """
    预处理图像用于模型预测
    """
    if transform is None:
        transform = get_single_image_transform()
    
    img_tensor = transform(image)
    img_tensor = img_tensor.unsqueeze(0)
    
    return img_tensor

def predict_single_image(model, image_tensor, device, top_k=3):
    """
    对单张图像进行预测
    """
    model.eval()
    
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        
        probs = F.softmax(outputs, dim=1)
        
        top_probs, top_indices = torch.topk(probs, k=top_k, dim=1)
        
        predicted_idx = top_indices[0][0].item()
        predicted_prob = top_probs[0][0].item()
    
    top_predictions = []
    for i in range(top_k):
        idx = top_indices[0][i].item()
        prob = top_probs[0][i].item()
        top_predictions.append({
            'class_index': idx,
            'class_name': CLASSES[idx],
            'probability': prob,
            'percentage': prob * 100
        })
    
    result = {
        'predicted_class_index': predicted_idx,
        'predicted_class_name': CLASSES[predicted_idx],
        'confidence': predicted_prob,
        'confidence_percentage': predicted_prob * 100,
        'top_predictions': top_predictions,
        'all_probabilities': probs[0].cpu().numpy()
    }
    
    return result

def predict_from_file(image_path, model_path='./models/best_model.pth', top_k=3, device=None):
    """
    从文件加载图像并进行预测
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"使用设备: {device}")
    print(f"图像路径: {image_path}")
    print(f"模型路径: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    model = FashionCNN(num_classes=len(CLASSES))
    model, _, _, _, _ = load_model(model_path, model, device=device)
    model = model.to(device)
    
    image = load_image(image_path)
    image_tensor = preprocess_image(image)
    
    result = predict_single_image(model, image_tensor, device, top_k=top_k)
    
    print("\n" + "="*50)
    print("预测结果")
    print("="*50)
    print(f"\n预测类别: {result['predicted_class_name']}")
    print(f"置信度: {result['confidence_percentage']:.2f}%")
    
    print(f"\nTop {top_k} 预测:")
    print("-" * 40)
    for i, pred in enumerate(result['top_predictions']):
        print(f"  {i+1}. {pred['class_name']:15s} ({pred['percentage']:.2f}%)")
    
    return result, image

def predict_random_test_samples(model_path='./models/best_model.pth', num_samples=5, device=None):
    """
    从测试集中随机选择样本进行预测
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"使用设备: {device}")
    print(f"模型路径: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print("\n加载数据集...")
    _, _, test_loader, _ = get_data_loaders(batch_size=1)
    
    model = FashionCNN(num_classes=len(CLASSES))
    model, _, _, _, _ = load_model(model_path, model, device=device)
    model = model.to(device)
    
    test_dataset = test_loader.dataset
    
    random_indices = random.sample(range(len(test_dataset)), num_samples)
    
    results = []
    
    print(f"\n" + "="*50)
    print(f"随机预测 {num_samples} 个测试样本")
    print("="*50)
    
    correct_count = 0
    
    for idx, sample_idx in enumerate(random_indices):
        image, label = test_dataset[sample_idx]
        image_tensor = image.unsqueeze(0)
        
        result = predict_single_image(model, image_tensor, device, top_k=3)
        
        is_correct = (result['predicted_class_index'] == label)
        if is_correct:
            correct_count += 1
        
        image_np = image.squeeze().numpy()
        
        results.append({
            'sample_index': sample_idx,
            'image': image_np,
            'true_label': label,
            'true_class_name': CLASSES[label],
            'prediction': result,
            'is_correct': is_correct
        })
        
        status = "✓" if is_correct else "✗"
        print(f"\n样本 {idx+1} [{status}]:")
        print(f"  真实类别: {CLASSES[label]}")
        print(f"  预测类别: {result['predicted_class_name']} ({result['confidence_percentage']:.1f}%)")
        if not is_correct:
            print(f"  状态: 预测错误!")
    
    accuracy = 100.0 * correct_count / num_samples
    print(f"\n" + "="*50)
    print(f"本次预测准确率: {accuracy:.2f}% ({correct_count}/{num_samples})")
    print("="*50)
    
    return results

def visualize_prediction(image, result, true_label=None, save_path=None):
    """
    可视化预测结果
    """
    set_matplotlib_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1 = axes[0]
    if isinstance(image, Image.Image):
        img_np = np.array(image)
    else:
        img_np = image
    
    ax1.imshow(img_np, cmap='gray' if len(img_np.shape) == 2 else None)
    ax1.axis('off')
    
    title_color = 'green'
    title_text = f"预测: {result['predicted_class_name']}\n置信度: {result['confidence_percentage']:.1f}%"
    
    if true_label is not None:
        true_name = CLASSES[true_label]
        if result['predicted_class_index'] == true_label:
            title_text = f"✓ 正确\n真实: {true_name}\n预测: {result['predicted_class_name']}\n置信度: {result['confidence_percentage']:.1f}%"
            title_color = 'green'
        else:
            title_text = f"✗ 错误\n真实: {true_name}\n预测: {result['predicted_class_name']}\n置信度: {result['confidence_percentage']:.1f}%"
            title_color = 'red'
    
    ax1.set_title(title_text, fontsize=12, color=title_color)
    
    ax2 = axes[1]
    top_preds = result['top_predictions']
    class_names = [p['class_name'] for p in top_preds]
    percentages = [p['percentage'] for p in top_preds]
    
    colors = ['#4CAF50' if p['class_index'] == result['predicted_class_index'] else '#2196F3' 
              for p in top_preds]
    
    bars = ax2.barh(range(len(class_names)), percentages, color=colors)
    ax2.set_yticks(range(len(class_names)))
    ax2.set_yticklabels(class_names)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 105)
    ax2.set_xlabel('置信度 (%)', fontsize=10)
    ax2.set_title('Top 预测分布', fontsize=12)
    
    for bar, pct in zip(bars, percentages):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f'{pct:.1f}%', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化结果已保存到: {save_path}")
    
    plt.show()
    plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Fashion-MNIST 图像预测')
    parser.add_argument('--mode', type=str, default='random',
                        choices=['file', 'random'],
                        help='预测模式: file=从文件加载, random=随机测试样本')
    parser.add_argument('--image_path', type=str, default=None,
                        help='图像文件路径 (用于file模式)')
    parser.add_argument('--model_path', type=str, default='./models/best_model.pth',
                        help='模型文件路径')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='随机预测的样本数 (用于random模式)')
    parser.add_argument('--top_k', type=int, default=3,
                        help='显示前k个预测结果')
    parser.add_argument('--save_visualization', action='store_true',
                        help='保存可视化结果')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.mode == 'file':
        if args.image_path is None:
            print("错误: file模式需要提供 --image_path 参数")
            return
        
        result, image = predict_from_file(
            args.image_path,
            args.model_path,
            args.top_k,
            device
        )
        
        if args.save_visualization:
            save_path = './models/prediction_visualization.png'
            visualize_prediction(image, result, save_path=save_path)
        else:
            visualize_prediction(image, result)
    
    else:
        results = predict_random_test_samples(
            args.model_path,
            args.num_samples,
            device
        )
        
        for i, result in enumerate(results):
            print(f"\n可视化样本 {i+1}...")
            save_path = None
            if args.save_visualization:
                save_path = f'./models/prediction_sample_{i+1}.png'
            visualize_prediction(
                result['image'],
                result['prediction'],
                result['true_label'],
                save_path=save_path
            )

if __name__ == "__main__":
    main()
