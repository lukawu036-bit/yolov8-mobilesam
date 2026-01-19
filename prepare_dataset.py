"""
YOLOv8 数据集准备工具
帮助将数据集组织成 YOLO 格式
"""
import os
import shutil
from pathlib import Path
import random

def create_yolo_structure(base_path):
    """
    创建 YOLO 数据集目录结构
    
    Args:
        base_path: 数据集根目录
    """
    directories = [
        'train/images',
        'train/labels',
        'val/images',
        'val/labels',
        'test/images',  # 可选
        'test/labels',  # 可选
    ]
    
    for dir_path in directories:
        full_path = os.path.join(base_path, dir_path)
        os.makedirs(full_path, exist_ok=True)
        print(f"创建目录: {full_path}")
    
    print(f"\n目录结构已创建在: {base_path}")


def split_dataset(
    images_dir,  # 图像目录
    labels_dir,  # 标签目录
    output_dir,  # 输出目录
    train_ratio=0.7,  # 训练集比例
    val_ratio=0.2,  # 验证集比例
    test_ratio=0.1,  # 测试集比例（可选）
    seed=42,  # 随机种子
):
    """
    将数据集分割为训练集、验证集和测试集
    
    Args:
        images_dir: 原始图像目录
        labels_dir: 原始标签目录
        output_dir: 输出目录（将创建 train/val/test 子目录）
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
    """
    
    # 验证比例
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.01:
        raise ValueError("比例之和必须等于 1.0")
    
    # 创建输出目录结构
    create_yolo_structure(output_dir)
    
    # 获取所有图像文件
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        image_files.extend(Path(images_dir).glob(f'*{ext}'))
        image_files.extend(Path(images_dir).glob(f'*{ext.upper()}'))
    
    image_files = [str(f) for f in image_files]
    
    if len(image_files) == 0:
        raise ValueError(f"在 {images_dir} 中未找到图像文件")
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 随机打乱
    random.seed(seed)
    random.shuffle(image_files)
    
    # 计算分割点
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # 分割数据集
    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]
    
    print(f"\n数据集分割:")
    print(f"  训练集: {len(train_files)} 个文件")
    print(f"  验证集: {len(val_files)} 个文件")
    print(f"  测试集: {len(test_files)} 个文件")
    
    # 复制文件
    def copy_files(files, split_name):
        for img_path in files:
            # 获取文件名（不含扩展名）
            img_name = Path(img_path).stem
            img_ext = Path(img_path).suffix
            
            # 复制图像
            src_img = img_path
            dst_img = os.path.join(output_dir, split_name, 'images', f'{img_name}{img_ext}')
            shutil.copy2(src_img, dst_img)
            
            # 复制标签（如果存在）
            label_file = os.path.join(labels_dir, f'{img_name}.txt')
            if os.path.exists(label_file):
                dst_label = os.path.join(output_dir, split_name, 'labels', f'{img_name}.txt')
                shutil.copy2(label_file, dst_label)
            else:
                print(f"警告: 未找到标签文件 {label_file}")
    
    print("\n正在复制文件...")
    copy_files(train_files, 'train')
    print("训练集复制完成")
    
    copy_files(val_files, 'val')
    print("验证集复制完成")
    
    if test_files:
        copy_files(test_files, 'test')
        print("测试集复制完成")
    
    print(f"\n数据集准备完成！")
    print(f"输出目录: {output_dir}")


def convert_annotation_format():
    """
    转换标注格式的示例函数
    YOLO 格式: class_id center_x center_y width height (归一化坐标 0-1)
    """
    print("""
YOLO 标注格式说明:
- 每行一个物体
- 格式: class_id center_x center_y width height
- 所有坐标都是归一化的 (0-1)
- center_x, center_y 是边界框中心点相对于图像宽高的比例
- width, height 是边界框宽高相对于图像宽高的比例

示例:
0 0.5 0.5 0.3 0.4
表示:
- 类别 0
- 中心点在图像中心 (0.5, 0.5)
- 宽度为图像宽度的 30%
- 高度为图像高度的 40%
    """)


def main():
    """主函数示例"""
    print("=" * 60)
    print("YOLOv8 数据集准备工具")
    print("=" * 60)
    
    # 示例：分割数据集
    # 修改为你的实际路径
    images_dir = r'D:\datasets\raw_images'
    labels_dir = r'D:\datasets\raw_labels'
    output_dir = r'D:\datasets\yolo_dataset'
    
    if os.path.exists(images_dir) and os.path.exists(labels_dir):
        try:
            split_dataset(
                images_dir=images_dir,
                labels_dir=labels_dir,
                output_dir=output_dir,
                train_ratio=0.7,
                val_ratio=0.2,
                test_ratio=0.1,
            )
        except Exception as e:
            print(f"错误: {e}")
    else:
        print("请修改脚本中的路径为你的实际数据集路径")
        print("\n数据集目录结构应该是:")
        print("  raw_images/")
        print("    image1.jpg")
        print("    image2.jpg")
        print("    ...")
        print("  raw_labels/")
        print("    image1.txt")
        print("    image2.txt")
        print("    ...")
        
        convert_annotation_format()


if __name__ == '__main__':
    main()

