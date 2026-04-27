import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import os

def get_data_loaders(data_dir='./data', batch_size=64, val_split=0.1, num_workers=0):
    """
    下载并准备Fashion-MNIST数据集的DataLoader
    
    参数:
        data_dir: 数据存储目录
        batch_size: 批次大小
        val_split: 验证集比例 (从训练集中划分)
        num_workers: 数据加载工作进程数
    
    返回:
        train_loader: 训练集DataLoader
        val_loader: 验证集DataLoader
        test_loader: 测试集DataLoader
        classes: 类别名称列表
    """
    
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    full_train_dataset = torchvision.datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform_train
    )
    
    test_dataset = torchvision.datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform_test
    )
    
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    classes = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]
    
    print(f"数据集信息:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")
    print(f"  类别数: {len(classes)}")
    print(f"  图像尺寸: 28x28 灰度图")
    
    return train_loader, val_loader, test_loader, classes

def get_single_image_transform():
    """
    获取单张图像的预处理变换
    """
    return transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_data_loaders()
    
    for images, labels in train_loader:
        print(f"\n批次形状:")
        print(f"  图像: {images.shape}")
        print(f"  标签: {labels.shape}")
        break
