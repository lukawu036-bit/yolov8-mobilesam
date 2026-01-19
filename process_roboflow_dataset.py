"""
处理从 Roboflow 下载的 YOLOv8 数据集
Roboflow 导出的数据已经按照 YOLO 格式组织好了，只需要解压和验证
"""
import os
import zipfile
import yaml
from pathlib import Path
import shutil

def extract_zip(zip_path, extract_to=None):
    """
    解压 zip 文件
    
    Args:
        zip_path: zip 文件路径
        extract_to: 解压到的目录（默认为 zip 文件所在目录）
    
    Returns:
        解压后的目录路径
    """
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ZIP 文件不存在: {zip_path}")
    
    if extract_to is None:
        # 默认解压到 zip 文件所在目录
        extract_to = os.path.dirname(os.path.abspath(zip_path))
    
    # 创建解压目录（使用 zip 文件名，不含扩展名）
    zip_name = Path(zip_path).stem
    extract_path = os.path.join(extract_to, zip_name)
    
    print(f"正在解压 {zip_path} 到 {extract_path}...")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    
    print(f"解压完成！")
    return extract_path


def find_data_yaml(dataset_path):
    """查找 data.yaml 文件"""
    # 常见的可能位置
    possible_locations = [
        os.path.join(dataset_path, 'data.yaml'),
        os.path.join(dataset_path, 'dataset', 'data.yaml'),
        os.path.join(dataset_path, Path(dataset_path).name, 'data.yaml'),
    ]
    
    for location in possible_locations:
        if os.path.exists(location):
            return location
    
    # 递归搜索
    for root, dirs, files in os.walk(dataset_path):
        if 'data.yaml' in files:
            return os.path.join(root, 'data.yaml')
    
    return None


def validate_dataset_structure(dataset_path):
    """
    验证数据集结构是否符合 YOLO 格式
    
    Returns:
        (is_valid, issues, data_yaml_path)
    """
    issues = []
    data_yaml_path = None
    
    # 查找 data.yaml
    data_yaml_path = find_data_yaml(dataset_path)
    if not data_yaml_path:
        issues.append("未找到 data.yaml 配置文件")
    else:
        print(f"找到配置文件: {data_yaml_path}")
    
    # 检查常见的目录结构
    required_dirs = []
    optional_dirs = []
    
    # Roboflow 通常使用 train/valid/test 或 train/val/test
    train_dirs = ['train', 'Train']
    val_dirs = ['valid', 'val', 'Valid', 'Val']
    test_dirs = ['test', 'Test']
    
    found_train = False
    found_val = False
    
    for root, dirs, files in os.walk(dataset_path):
        # 检查是否有 train 目录
        for train_dir in train_dirs:
            train_path = os.path.join(root, train_dir)
            if os.path.exists(train_path):
                found_train = True
                # 检查是否有 images 和 labels
                train_images = os.path.join(train_path, 'images')
                train_labels = os.path.join(train_path, 'labels')
                if not os.path.exists(train_images):
                    issues.append(f"训练集缺少 images 目录: {train_path}")
                if not os.path.exists(train_labels):
                    issues.append(f"训练集缺少 labels 目录: {train_path}")
                break
        
        # 检查是否有 valid/val 目录
        for val_dir in val_dirs:
            val_path = os.path.join(root, val_dir)
            if os.path.exists(val_path):
                found_val = True
                val_images = os.path.join(val_path, 'images')
                val_labels = os.path.join(val_path, 'labels')
                if not os.path.exists(val_images):
                    issues.append(f"验证集缺少 images 目录: {val_path}")
                if not os.path.exists(val_labels):
                    issues.append(f"验证集缺少 labels 目录: {val_path}")
                break
    
    if not found_train:
        issues.append("未找到训练集目录 (train)")
    if not found_val:
        issues.append("未找到验证集目录 (valid/val)")
    
    is_valid = len(issues) == 0
    return is_valid, issues, data_yaml_path


def count_files(dataset_path):
    """统计数据集中的文件数量"""
    counts = {
        'train_images': 0,
        'train_labels': 0,
        'val_images': 0,
        'val_labels': 0,
        'test_images': 0,
        'test_labels': 0,
    }
    
    # 查找各个目录
    for root, dirs, files in os.walk(dataset_path):
        if 'train' in root.lower() and 'images' in root.lower():
            counts['train_images'] = len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        elif 'train' in root.lower() and 'labels' in root.lower():
            counts['train_labels'] = len([f for f in files if f.endswith('.txt')])
        elif ('valid' in root.lower() or 'val' in root.lower()) and 'images' in root.lower():
            counts['val_images'] = len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        elif ('valid' in root.lower() or 'val' in root.lower()) and 'labels' in root.lower():
            counts['val_labels'] = len([f for f in files if f.endswith('.txt')])
        elif 'test' in root.lower() and 'images' in root.lower():
            counts['test_images'] = len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        elif 'test' in root.lower() and 'labels' in root.lower():
            counts['test_labels'] = len([f for f in files if f.endswith('.txt')])
    
    return counts


def read_data_yaml(yaml_path):
    """读取 data.yaml 文件"""
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return data
    except Exception as e:
        print(f"读取 data.yaml 失败: {e}")
        return None


def fix_data_yaml_paths(yaml_path, dataset_path):
    """
    修复 data.yaml 中的路径（使用绝对路径）
    """
    data = read_data_yaml(yaml_path)
    if data is None:
        return False
    
    yaml_dir = os.path.dirname(yaml_path)
    
    # 更新路径为绝对路径
    if 'path' not in data or not os.path.isabs(data.get('path', '')):
        data['path'] = os.path.abspath(yaml_dir)
    
    # 确保 train 和 val 路径正确
    if 'train' in data:
        train_path = data['train']
        if not os.path.isabs(train_path):
            # 尝试相对路径
            full_train = os.path.join(yaml_dir, train_path)
            if os.path.exists(full_train):
                data['train'] = os.path.relpath(full_train, yaml_dir)
            else:
                # 尝试直接在当前目录查找
                for root, dirs, files in os.walk(yaml_dir):
                    if 'train' in dirs and 'images' in os.listdir(os.path.join(root, 'train')):
                        data['train'] = os.path.relpath(os.path.join(root, 'train'), yaml_dir)
                        break
    
    if 'val' in data:
        val_path = data['val']
        if not os.path.isabs(val_path):
            full_val = os.path.join(yaml_dir, val_path)
            if os.path.exists(full_val):
                data['val'] = os.path.relpath(full_val, yaml_dir)
            else:
                for root, dirs, files in os.walk(yaml_dir):
                    if 'valid' in dirs or 'val' in dirs:
                        val_dir = 'valid' if 'valid' in dirs else 'val'
                        if 'images' in os.listdir(os.path.join(root, val_dir)):
                            data['val'] = os.path.relpath(os.path.join(root, val_dir), yaml_dir)
                            break
    
    # 保存更新后的文件
    try:
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        print(f"已更新 data.yaml: {yaml_path}")
        return True
    except Exception as e:
        print(f"更新 data.yaml 失败: {e}")
        return False


def copy_data_yaml_to_project(yaml_path, project_dir='.'):
    """将 data.yaml 复制到项目目录"""
    if not os.path.exists(yaml_path):
        return None
    
    dest_path = os.path.join(project_dir, 'data.yaml')
    try:
        shutil.copy2(yaml_path, dest_path)
        print(f"已复制 data.yaml 到项目目录: {dest_path}")
        return dest_path
    except Exception as e:
        print(f"复制 data.yaml 失败: {e}")
        return None


def main():
    """主函数"""
    print("=" * 60)
    print("处理 Roboflow YOLOv8 数据集")
    print("=" * 60)
    
    # 获取 zip 文件路径
    zip_path = input("\n请输入 zip 文件路径（或直接拖拽文件到这里）: ").strip().strip('"')
    
    if not zip_path:
        print("错误: 未提供 zip 文件路径")
        return
    
    # 解压文件
    try:
        extract_path = extract_zip(zip_path)
        print(f"\n数据集解压到: {extract_path}")
    except Exception as e:
        print(f"解压失败: {e}")
        return
    
    # 验证数据集结构
    print("\n正在验证数据集结构...")
    is_valid, issues, data_yaml_path = validate_dataset_structure(extract_path)
    
    if not is_valid:
        print("  发现以下问题:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print(" 数据集结构验证通过！")
    
    # 统计文件数量
    print("\n数据集统计:")
    counts = count_files(extract_path)
    print(f"  训练集: {counts['train_images']} 张图像, {counts['train_labels']} 个标签文件")
    print(f"  验证集: {counts['val_images']} 张图像, {counts['val_labels']} 个标签文件")
    if counts['test_images'] > 0:
        print(f"  测试集: {counts['test_images']} 张图像, {counts['test_labels']} 个标签文件")
    
    # 处理 data.yaml
    if data_yaml_path:
        print(f"\n找到配置文件: {data_yaml_path}")
        data = read_data_yaml(data_yaml_path)
        if data:
            print("\n数据集信息:")
            if 'names' in data:
                names = data['names']
                # 处理 names 可能是列表或字典的情况
                if isinstance(names, dict):
                    names_list = list(names.values())
                elif isinstance(names, list):
                    names_list = names
                else:
                    names_list = [str(names)]
                print(f"  类别数量: {len(names_list)}")
                print(f"  类别名称: {names_list}")
            if 'nc' in data:
                print(f"  类别数 (nc): {data['nc']}")
        
        # 修复路径
        print("\n正在修复配置文件路径...")
        fix_data_yaml_paths(data_yaml_path, extract_path)
        
        # 复制到项目目录
        copy_choice = input("\n是否将 data.yaml 复制到当前项目目录？(y/n): ").strip().lower()
        if copy_choice == 'y':
            copy_data_yaml_to_project(data_yaml_path)
    else:
        print("  未找到 data.yaml 文件")
        print("你可能需要手动创建配置文件，或检查数据集是否正确解压")
    
    # 总结
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"\n数据集位置: {extract_path}")
    if data_yaml_path:
        print(f"配置文件: {data_yaml_path}")
        print("\n现在可以开始训练了:")
        print("  python train_yolo.py")
        print("\n注意: 如果 data.yaml 不在项目目录，请修改 train_yolo.py 中的 data_yaml 路径")
    else:
        print("\n请先创建 data.yaml 配置文件，然后运行:")
        print("  python create_data_yaml.py")


if __name__ == '__main__':
    main()

