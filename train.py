import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_loader import get_data_loaders
from src.models.model import FashionCNN, save_model

def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs):
    """
    训练一个epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    start_time = time.time()
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"  批次 [{batch_idx + 1}/{len(train_loader)}] "
                  f"损失: {loss.item():.4f} "
                  f"已用时间: {elapsed:.2f}s")
    
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, val_loader, criterion, device):
    """
    验证模型
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / len(val_loader.dataset)
    val_acc = 100.0 * correct / total
    
    return val_loss, val_acc

def train_model(config):
    """
    完整的模型训练流程
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    if torch.cuda.is_available():
        print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")
    
    print("\n" + "="*50)
    print("加载数据集...")
    train_loader, val_loader, test_loader, classes = get_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        val_split=config['val_split'],
        num_workers=config['num_workers']
    )
    
    print("\n" + "="*50)
    print("初始化模型...")
    model = FashionCNN(
        num_classes=len(classes),
        dropout_rate=config['dropout_rate']
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数数量: {total_params:,}")
    print(f"  可训练参数数量: {trainable_params:,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    if config['scheduler_type'] == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
    elif config['scheduler_type'] == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['num_epochs'],
            eta_min=1e-6
        )
    else:
        scheduler = None
    
    best_val_acc = 0.0
    best_val_loss = float('inf')
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rates': []
    }
    
    print("\n" + "="*50)
    print("开始训练...")
    print("="*50)
    
    start_time = time.time()
    
    for epoch in range(1, config['num_epochs'] + 1):
        epoch_start_time = time.time()
        
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)
        
        print(f"\nEpoch [{epoch}/{config['num_epochs']}] - 学习率: {current_lr:.6f}")
        print("-" * 40)
        
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, config['num_epochs']
        )
        
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - epoch_start_time
        
        print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
        print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.2f}%")
        print(f"本epoch耗时: {epoch_time:.2f}s")
        
        if scheduler is not None:
            old_lr = optimizer.param_groups[0]['lr']
            
            if config['scheduler_type'] == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
            
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != old_lr:
                print(f"-> 学习率已调整: {old_lr:.6f} -> {new_lr:.6f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            
            model_path = os.path.join(config['save_dir'], 'best_model.pth')
            save_model(model, optimizer, epoch, val_loss, model_path, scheduler)
            print(f"-> 新的最佳模型已保存! (准确率: {val_acc:.2f}%)")
        
        if epoch % config['save_every'] == 0:
            model_path = os.path.join(config['save_dir'], f'checkpoint_epoch_{epoch}.pth')
            save_model(model, optimizer, epoch, val_loss, model_path, scheduler)
    
    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print("\n" + "="*50)
    print("训练完成!")
    print("="*50)
    print(f"总训练时间: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    
    return model, history, best_val_acc

def main():
    config = {
        'data_dir': './data',
        'save_dir': './models',
        'batch_size': 64,
        'num_epochs': 30,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'dropout_rate': 0.25,
        'val_split': 0.1,
        'num_workers': 0,
        'scheduler_type': 'plateau',
        'save_every': 5,
        'seed': 42
    }
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed(config['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print("="*50)
    print("Fashion-MNIST CNN 图像分类训练")
    print("="*50)
    print(f"\n训练配置:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    model, history, best_val_acc = train_model(config)
    
    import json
    history_path = os.path.join(config['save_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump({k: [float(v) for v in vals] if isinstance(vals, list) else float(vals) 
                   for k, vals in history.items()}, f, indent=2)
    print(f"\n训练历史已保存到: {history_path}")

if __name__ == "__main__":
    main()
