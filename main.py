import argparse
import os
import sys
import torch

def print_banner():
    """
    打印项目欢迎横幅
    """
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                                  ║
║      Fashion-MNIST 图像分类系统 (PyTorch)                      ║
║                                                                  ║
║      基于卷积神经网络的时尚服饰分类                              ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def print_menu():
    """
    打印功能菜单
    """
    menu = """
可用功能:
────────────────────────────────────────
1. train      - 训练模型
2. evaluate   - 评估模型性能
3. predict    - 单图预测 (随机测试样本)
4. predict_file - 单图预测 (从文件)
5. visualize  - 生成可视化报告
6. full       - 完整流程 (训练+评估+可视化)
────────────────────────────────────────

使用示例:
  python main.py train
  python main.py evaluate
  python main.py predict --num_samples 10
  python main.py predict_file --image_path ./test_image.png
  python main.py full
    """
    print(menu)

def run_train(args):
    """
    运行训练流程
    """
    from train import main as train_main
    print("\n" + "="*60)
    print("开始训练模型...")
    print("="*60)
    
    try:
        train_main()
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

def run_evaluate(args):
    """
    运行评估流程
    """
    from evaluate import main as evaluate_main
    print("\n" + "="*60)
    print("开始评估模型...")
    print("="*60)
    
    model_path = args.model_path if hasattr(args, 'model_path') else './models/best_model.pth'
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 'python main.py train' 训练模型")
        return
    
    try:
        evaluate_main(model_path)
    except Exception as e:
        print(f"评估过程中出错: {e}")
        import traceback
        traceback.print_exc()

def run_predict(args):
    """
    运行预测流程 (随机测试样本)
    """
    from predict import predict_random_test_samples, visualize_prediction
    print("\n" + "="*60)
    print("开始随机预测...")
    print("="*60)
    
    model_path = args.model_path if hasattr(args, 'model_path') else './models/best_model.pth'
    num_samples = args.num_samples if hasattr(args, 'num_samples') else 5
    save_vis = args.save_visualization if hasattr(args, 'save_visualization') else False
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 'python main.py train' 训练模型")
        return
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        results = predict_random_test_samples(model_path, num_samples, device)
        
        for i, result in enumerate(results):
            save_path = None
            if save_vis:
                os.makedirs('./models', exist_ok=True)
                save_path = f'./models/prediction_{i+1}.png'
            
            visualize_prediction(
                result['image'],
                result['prediction'],
                result['true_label'],
                save_path=save_path
            )
            
    except Exception as e:
        print(f"预测过程中出错: {e}")
        import traceback
        traceback.print_exc()

def run_predict_file(args):
    """
    运行预测流程 (从文件)
    """
    from predict import predict_from_file, visualize_prediction
    print("\n" + "="*60)
    print("开始文件预测...")
    print("="*60)
    
    image_path = args.image_path if hasattr(args, 'image_path') else None
    model_path = args.model_path if hasattr(args, 'model_path') else './models/best_model.pth'
    top_k = args.top_k if hasattr(args, 'top_k') else 3
    save_vis = args.save_visualization if hasattr(args, 'save_visualization') else False
    
    if image_path is None:
        print("错误: 请提供图像路径 --image_path")
        print("使用示例: python main.py predict_file --image_path ./test.png")
        return
    
    if not os.path.exists(image_path):
        print(f"错误: 图像文件不存在: {image_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 'python main.py train' 训练模型")
        return
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        result, image = predict_from_file(image_path, model_path, top_k, device)
        
        save_path = None
        if save_vis:
            os.makedirs('./models', exist_ok=True)
            save_path = './models/prediction_result.png'
        
        visualize_prediction(image, result, save_path=save_path)
        
    except Exception as e:
        print(f"预测过程中出错: {e}")
        import traceback
        traceback.print_exc()

def run_visualize(args):
    """
    运行可视化流程
    """
    from src.utils.visualization import create_complete_visualization_report
    print("\n" + "="*60)
    print("生成可视化报告...")
    print("="*60)
    
    history_path = './models/training_history.json'
    
    if not os.path.exists(history_path):
        print(f"错误: 训练历史文件不存在: {history_path}")
        print("请先运行 'python main.py train' 训练模型")
        return
    
    try:
        create_complete_visualization_report(history_path, './models')
    except Exception as e:
        print(f"可视化过程中出错: {e}")
        import traceback
        traceback.print_exc()

def run_full(args):
    """
    运行完整流程 (训练 + 评估 + 可视化)
    """
    print("\n" + "="*60)
    print("开始完整流程...")
    print("="*60)
    
    print("\n[阶段 1/3] 训练模型...")
    run_train(args)
    
    model_path = './models/best_model.pth'
    if not os.path.exists(model_path):
        print("\n错误: 训练未成功完成，模型文件不存在")
        return
    
    print("\n" + "="*60)
    print("[阶段 2/3] 评估模型...")
    print("="*60)
    run_evaluate(args)
    
    print("\n" + "="*60)
    print("[阶段 3/3] 生成可视化报告...")
    print("="*60)
    run_visualize(args)
    
    print("\n" + "="*60)
    print("完整流程已完成!")
    print("="*60)
    print("\n输出文件:")
    print("  - ./models/best_model.pth          (最佳模型)")
    print("  - ./models/training_history.json    (训练历史)")
    print("  - ./models/evaluation_results.json  (评估结果)")
    print("  - ./models/confusion_matrix.png     (混淆矩阵)")
    print("  - ./models/per_class_accuracy.png   (类别准确率)")
    print("  - ./models/training_history.png     (训练曲线)")
    print("  - ./models/learning_rate.png        (学习率曲线)")

def main():
    print_banner()
    
    parser = argparse.ArgumentParser(
        description='Fashion-MNIST 图像分类系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python main.py train                              # 训练模型
  python main.py evaluate                           # 评估模型
  python main.py predict --num_samples 10          # 预测10个随机样本
  python main.py predict_file --image_path test.png # 从文件预测
  python main.py full                               # 完整流程
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    subparsers.add_parser('train', help='训练模型')
    
    evaluate_parser = subparsers.add_parser('evaluate', help='评估模型')
    evaluate_parser.add_argument('--model_path', type=str, 
                                 default='./models/best_model.pth',
                                 help='模型路径')
    
    predict_parser = subparsers.add_parser('predict', help='随机预测')
    predict_parser.add_argument('--model_path', type=str,
                                default='./models/best_model.pth',
                                help='模型路径')
    predict_parser.add_argument('--num_samples', type=int, default=5,
                                help='预测样本数')
    predict_parser.add_argument('--save_visualization', action='store_true',
                                help='保存可视化结果')
    
    predict_file_parser = subparsers.add_parser('predict_file', help='文件预测')
    predict_file_parser.add_argument('--image_path', type=str, required=True,
                                      help='图像文件路径')
    predict_file_parser.add_argument('--model_path', type=str,
                                      default='./models/best_model.pth',
                                      help='模型路径')
    predict_file_parser.add_argument('--top_k', type=int, default=3,
                                      help='显示前k个预测')
    predict_file_parser.add_argument('--save_visualization', action='store_true',
                                      help='保存可视化结果')
    
    subparsers.add_parser('visualize', help='生成可视化报告')
    subparsers.add_parser('full', help='完整流程')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        print_menu()
        return
    
    command_map = {
        'train': run_train,
        'evaluate': run_evaluate,
        'predict': run_predict,
        'predict_file': run_predict_file,
        'visualize': run_visualize,
        'full': run_full
    }
    
    if args.command in command_map:
        command_map[args.command](args)
    else:
        print(f"未知命令: {args.command}")
        print_menu()

if __name__ == "__main__":
    main()
