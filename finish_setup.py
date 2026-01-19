"""
完成数据集设置 - 将 data.yaml 复制到项目目录并准备训练
"""
import os
import shutil
import yaml

def finish_setup(dataset_dir=None):
    """
    完成数据集设置
    
    Args:
        dataset_dir: 数据集目录（如果不提供，会尝试自动查找）
    """
    print("=" * 60)
    print("完成数据集设置")
    print("=" * 60)
    
    # 如果没有提供目录，尝试查找
    if dataset_dir is None:
        # 查找当前目录下可能的 Roboflow 数据集目录
        current_dir = os.getcwd()
        for item in os.listdir(current_dir):
            item_path = os.path.join(current_dir, item)
            if os.path.isdir(item_path) and 'roboflow' in item.lower():
                # 检查是否有 data.yaml
                yaml_path = os.path.join(item_path, 'data.yaml')
                if os.path.exists(yaml_path):
                    dataset_dir = item_path
                    print(f"自动找到数据集目录: {dataset_dir}")
                    break
        
        # 如果还没找到，查找所有包含 data.yaml 的目录
        if dataset_dir is None:
            for root, dirs, files in os.walk(current_dir):
                if 'data.yaml' in files:
                    dataset_dir = root
                    print(f"找到数据集目录: {dataset_dir}")
                    break
    
    if dataset_dir is None or not os.path.exists(dataset_dir):
        print("\n错误: 未找到数据集目录")
        print("请手动指定数据集目录，或确保 data.yaml 在当前目录的子目录中")
        return False
    
    # 查找 data.yaml
    data_yaml_path = os.path.join(dataset_dir, 'data.yaml')
    if not os.path.exists(data_yaml_path):
        # 尝试在子目录中查找
        for root, dirs, files in os.walk(dataset_dir):
            if 'data.yaml' in files:
                data_yaml_path = os.path.join(root, 'data.yaml')
                break
    
    if not os.path.exists(data_yaml_path):
        print(f"\n错误: 在 {dataset_dir} 中未找到 data.yaml")
        return False
    
    print(f"\n找到配置文件: {data_yaml_path}")
    
    # 读取并显示数据集信息
    try:
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        print("\n数据集信息:")
        if 'names' in data:
            names = data['names']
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
    except Exception as e:
        print(f"读取配置文件时出错: {e}")
    
    # 复制 data.yaml 到项目目录
    dest_yaml = os.path.join(os.getcwd(), 'data.yaml')
    
    if os.path.exists(dest_yaml):
        overwrite = input(f"\ndata.yaml 已存在，是否覆盖？(y/n): ").strip().lower()
        if overwrite != 'y':
            print("跳过复制")
            return True
    
    try:
        shutil.copy2(data_yaml_path, dest_yaml)
        print(f"\n✅ 已复制 data.yaml 到项目目录")
        print(f"   位置: {dest_yaml}")
        
        # 更新路径（如果需要）
        try:
            with open(dest_yaml, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            # 如果 path 是相对路径，更新为绝对路径
            if 'path' in data:
                if not os.path.isabs(data['path']):
                    data['path'] = os.path.abspath(dataset_dir)
                else:
                    # 如果已经是绝对路径，检查是否存在
                    if not os.path.exists(data['path']):
                        data['path'] = os.path.abspath(dataset_dir)
            
            # 确保 train 和 val 路径正确
            yaml_dir = os.path.dirname(data_yaml_path)
            if 'train' in data:
                train_path = data['train']
                if not os.path.isabs(train_path):
                    full_train = os.path.join(yaml_dir, train_path)
                    if os.path.exists(full_train):
                        data['train'] = os.path.relpath(full_train, os.path.dirname(dest_yaml))
            
            if 'val' in data:
                val_path = data['val']
                if not os.path.isabs(val_path):
                    full_val = os.path.join(yaml_dir, val_path)
                    if os.path.exists(full_val):
                        data['val'] = os.path.relpath(full_val, os.path.dirname(dest_yaml))
            
            with open(dest_yaml, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            
            print("✅ 已更新配置文件路径")
        except Exception as e:
            print(f"更新路径时出错（可以忽略）: {e}")
        
        return True
    except Exception as e:
        print(f"复制失败: {e}")
        return False


def main():
    import sys
    
    dataset_dir = None
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
    
    success = finish_setup(dataset_dir)
    
    if success:
        print("\n" + "=" * 60)
        print("✅ 设置完成！现在可以开始训练了")
        print("=" * 60)
        print("\n运行以下命令开始训练:")
        print("  python train_yolo.py")
        print("\n或者修改 train_yolo.py 中的参数后运行:")
        print("  - model_size: 'n' (nano) 到 'x' (extra large)")
        print("  - epochs: 训练轮数（建议 100-200）")
        print("  - batch: 批次大小（根据 GPU 内存调整）")
    else:
        print("\n设置未完成，请检查错误信息")


if __name__ == '__main__':
    main()

