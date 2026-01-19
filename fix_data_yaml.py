"""
修复 data.yaml 路径配置
"""
import os
import yaml
from pathlib import Path

def fix_data_yaml(yaml_path='data.yaml', dataset_dir=None):
    """
    修复 data.yaml 文件中的路径配置
    
    Args:
        yaml_path: data.yaml 文件路径
        dataset_dir: 数据集根目录（如果不提供，会尝试自动查找）
    """
    if not os.path.exists(yaml_path):
        print(f"错误: 文件不存在 {yaml_path}")
        return False
    
    # 读取当前配置
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"当前配置:")
    print(f"  path: {data.get('path', '未设置')}")
    print(f"  train: {data.get('train', '未设置')}")
    print(f"  val: {data.get('val', '未设置')}")
    
    # 如果没有提供数据集目录，尝试自动查找
    if dataset_dir is None:
        # 查找包含 train 和 valid 目录的文件夹
        current_dir = os.path.dirname(os.path.abspath(yaml_path)) or os.getcwd()
        
        # 检查当前目录
        if os.path.exists(os.path.join(current_dir, 'train')) and os.path.exists(os.path.join(current_dir, 'valid')):
            dataset_dir = current_dir
        else:
            # 查找子目录
            for item in os.listdir(current_dir):
                item_path = os.path.join(current_dir, item)
                if os.path.isdir(item_path):
                    if 'roboflow' in item.lower() or 'detect' in item.lower():
                        train_path = os.path.join(item_path, 'train')
                        valid_path = os.path.join(item_path, 'valid')
                        if os.path.exists(train_path) and os.path.exists(valid_path):
                            dataset_dir = item_path
                            print(f"自动找到数据集目录: {dataset_dir}")
                            break
    
    if dataset_dir is None:
        # 手动输入
        dataset_dir = input("\n请输入数据集根目录路径: ").strip().strip('"')
        if not os.path.exists(dataset_dir):
            print(f"错误: 目录不存在 {dataset_dir}")
            return False
    
    dataset_dir = os.path.abspath(dataset_dir)
    print(f"\n使用数据集目录: {dataset_dir}")
    
    # 检查目录结构
    train_dir = os.path.join(dataset_dir, 'train')
    valid_dir = os.path.join(dataset_dir, 'valid')
    val_dir = os.path.join(dataset_dir, 'val')
    
    # 确定验证集目录名称（valid 或 val）
    if os.path.exists(valid_dir):
        val_dir_name = 'valid'
    elif os.path.exists(val_dir):
        val_dir_name = 'val'
    else:
        print(f"错误: 未找到验证集目录（valid 或 val）")
        return False
    
    if not os.path.exists(train_dir):
        print(f"错误: 未找到训练集目录 {train_dir}")
        return False
    
    # 检查 images 和 labels 目录
    train_images = os.path.join(train_dir, 'images')
    train_labels = os.path.join(train_dir, 'labels')
    val_images = os.path.join(dataset_dir, val_dir_name, 'images')
    val_labels = os.path.join(dataset_dir, val_dir_name, 'labels')
    
    if not os.path.exists(train_images):
        print(f"错误: 训练集 images 目录不存在: {train_images}")
        return False
    if not os.path.exists(val_images):
        print(f"错误: 验证集 images 目录不存在: {val_images}")
        return False
    
    # 更新配置
    data['path'] = dataset_dir  # 数据集根目录（绝对路径）
    data['train'] = 'train/images'  # 相对于 path
    data['val'] = f'{val_dir_name}/images'  # 相对于 path
    
    # 如果有 test，也更新
    if 'test' in data:
        test_dir = os.path.join(dataset_dir, 'test')
        if os.path.exists(test_dir):
            data['test'] = 'test/images'
        else:
            del data['test']
    
    # 保存更新后的配置
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"\n✅ 配置已更新!")
    print(f"\n新配置:")
    print(f"  path: {data['path']}")
    print(f"  train: {data['train']}")
    print(f"  val: {data['val']}")
    
    # 验证路径
    train_full = os.path.join(data['path'], data['train'])
    val_full = os.path.join(data['path'], data['val'])
    
    print(f"\n验证路径:")
    print(f"  训练集: {train_full} {'✅' if os.path.exists(train_full) else '❌'}")
    print(f"  验证集: {val_full} {'✅' if os.path.exists(val_full) else '❌'}")
    
    return True


def main():
    import sys
    
    yaml_path = 'data.yaml'
    dataset_dir = None
    
    if len(sys.argv) > 1:
        yaml_path = sys.argv[1]
    if len(sys.argv) > 2:
        dataset_dir = sys.argv[2]
    
    print("=" * 60)
    print("修复 data.yaml 路径配置")
    print("=" * 60)
    
    success = fix_data_yaml(yaml_path, dataset_dir)
    
    if success:
        print("\n" + "=" * 60)
        print("✅ 修复完成！现在可以开始训练了")
        print("=" * 60)
        print("\n运行: python train_yolo.py")
    else:
        print("\n修复失败，请检查错误信息")


if __name__ == '__main__':
    main()

