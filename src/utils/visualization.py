import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns
import os
import json

CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

CLASS_COLORS = [
    '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
    '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9'
]

def set_plot_style():
    """
    设置统一的绘图样式
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 150

def plot_training_history(history, save_path=None, show=True):
    """
    绘制训练历史曲线（损失和准确率）
    """
    set_plot_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='训练损失')
    ax1.plot(epochs, history['val_loss'], 'r--', linewidth=2, label='验证损失')
    ax1.fill_between(epochs, history['train_loss'], alpha=0.1, color='blue')
    ax1.fill_between(epochs, history['val_loss'], alpha=0.1, color='red')
    
    ax1.set_title('训练与验证损失', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('损失', fontsize=12)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(epochs, history['train_acc'], 'g-', linewidth=2, label='训练准确率')
    ax2.plot(epochs, history['val_acc'], 'm--', linewidth=2, label='验证准确率')
    ax2.fill_between(epochs, history['train_acc'], alpha=0.1, color='green')
    ax2.fill_between(epochs, history['val_acc'], alpha=0.1, color='magenta')
    
    max_train_acc = max(history['train_acc'])
    max_val_acc = max(history['val_acc'])
    ax2.axhline(y=max_val_acc, color='gray', linestyle=':', alpha=0.7)
    ax2.text(1, max_val_acc + 0.5, f'最佳: {max_val_acc:.2f}%', 
             fontsize=9, verticalalignment='bottom')
    
    ax2.set_title('训练与验证准确率', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('准确率 (%)', fontsize=12)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=min(history['train_acc']) - 5, top=100)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', facecolor='white')
        print(f"训练历史图已保存到: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()

def plot_learning_rate(history, save_path=None, show=True):
    """
    绘制学习率变化曲线
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    epochs = range(1, len(history['learning_rates']) + 1)
    lrs = history['learning_rates']
    
    ax.semilogy(epochs, lrs, 'purple', linewidth=2, marker='o', markersize=4)
    ax.fill_between(epochs, lrs, alpha=0.2, color='purple')
    
    ax.set_title('学习率变化', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('学习率 (对数尺度)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', facecolor='white')
        print(f"学习率图已保存到: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()

def visualize_dataset_samples(data_loader, num_samples=25, save_path=None, show=True):
    """
    可视化数据集中的样本
    """
    set_plot_style()
    
    data_iter = iter(data_loader)
    images, labels = next(data_iter)
    
    images = images[:num_samples]
    labels = labels[:num_samples]
    
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    fig.suptitle('Fashion-MNIST 数据集样本', fontsize=16, fontweight='bold', y=0.98)
    
    for i, ax in enumerate(axes.flat):
        if i < len(images):
            img = images[i].squeeze().numpy()
            label = labels[i].item()
            
            ax.imshow(img, cmap='gray')
            ax.set_title(CLASSES[label], fontsize=10, color=CLASS_COLORS[label])
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', facecolor='white')
        print(f"数据集样本图已保存到: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()

def visualize_predictions(model, data_loader, device, num_samples=16, save_path=None, show=True):
    """
    可视化模型预测结果
    """
    set_plot_style()
    
    model.eval()
    
    data_iter = iter(data_loader)
    images, labels = next(data_iter)
    
    images = images[:num_samples].to(device)
    labels = labels[:num_samples]
    
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        probs = torch.softmax(outputs, dim=1)
    
    images = images.cpu()
    predicted = predicted.cpu()
    
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(14, 14))
    fig.suptitle('模型预测结果', fontsize=16, fontweight='bold', y=0.98)
    
    for i, ax in enumerate(axes.flat):
        if i < len(images):
            img = images[i].squeeze().numpy()
            true_label = labels[i].item()
            pred_label = predicted[i].item()
            confidence = probs[i, pred_label].item() * 100
            
            is_correct = (true_label == pred_label)
            
            ax.imshow(img, cmap='gray')
            
            title_color = 'green' if is_correct else 'red'
            status = '✓' if is_correct else '✗'
            
            title = (f"{status}\n"
                    f"真实: {CLASSES[true_label]}\n"
                    f"预测: {CLASSES[pred_label]}\n"
                    f"置信度: {confidence:.1f}%")
            
            ax.set_title(title, fontsize=8, color=title_color)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', facecolor='white')
        print(f"预测结果图已保存到: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()

def visualize_feature_embeddings(model, data_loader, device, num_samples=1000, 
                                  method='tsne', save_path=None, show=True):
    """
    可视化特征嵌入（t-SNE或PCA）
    """
    set_plot_style()
    
    model.eval()
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            features = model.get_features(images)
            features = features.view(features.size(0), -1)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
            
            if len(np.concatenate(all_features)) >= num_samples:
                break
    
    features = np.concatenate(all_features)[:num_samples]
    labels = np.concatenate(all_labels)[:num_samples]
    
    print(f"正在计算 {method.upper()} 降维...")
    
    if method == 'tsne':
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        embeddings = tsne.fit_transform(features)
        title = '特征空间 t-SNE 可视化'
    else:
        pca = PCA(n_components=2, random_state=42)
        embeddings = pca.fit_transform(features)
        title = f'特征空间 PCA 可视化 (解释方差: {sum(pca.explained_variance_ratio_):.2%})'
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    scatter = ax.scatter(
        embeddings[:, 0], embeddings[:, 1],
        c=labels, cmap='tab10', alpha=0.7, s=30,
        edgecolors='white', linewidths=0.5
    )
    
    handles, _ = scatter.legend_elements(prop='colors')
    ax.legend(
        handles, CLASSES,
        loc='center left', bbox_to_anchor=(1, 0.5),
        fontsize=10, title='类别'
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('维度 1', fontsize=12)
    ax.set_ylabel('维度 2', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', facecolor='white')
        print(f"特征嵌入图已保存到: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()

def load_training_history(history_path):
    """
    从JSON文件加载训练历史
    """
    with open(history_path, 'r') as f:
        history = json.load(f)
    return history

def create_complete_visualization_report(history_path, output_dir='./models'):
    """
    创建完整的可视化报告
    """
    os.makedirs(output_dir, exist_ok=True)
    
    history = load_training_history(history_path)
    
    print("\n生成可视化报告...")
    
    plot_training_history(
        history, 
        save_path=os.path.join(output_dir, 'training_history.png'),
        show=False
    )
    
    if 'learning_rates' in history:
        plot_learning_rate(
            history,
            save_path=os.path.join(output_dir, 'learning_rate.png'),
            show=False
        )
    
    print("\n可视化报告已生成完成!")
    print(f"输出目录: {output_dir}")

if __name__ == "__main__":
    import sys
    import os
    
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    history_path = './models/training_history.json'
    if os.path.exists(history_path):
        create_complete_visualization_report(history_path)
    else:
        print(f"训练历史文件不存在: {history_path}")
        print("请先运行 train.py 训练模型")
