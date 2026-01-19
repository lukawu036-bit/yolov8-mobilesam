"""
Create YOLOv8 Dataset Configuration File
"""
import os
import yaml

def create_data_yaml(
    dataset_path,  # Dataset root directory
    train_path,  # Training set path (relative to dataset_path)
    val_path,  # Validation set path (relative to dataset_path)
    test_path=None,  # Test set path (optional)
    class_names=None,  # Class names list
    output_file='data.yaml',  # Output file name
):
    """
    Create YOLOv8 dataset configuration file
    
    Args:
        dataset_path: Absolute path to dataset root directory
        train_path: Training set path (relative to dataset_path, e.g., 'train/images')
        val_path: Validation set path (relative to dataset_path, e.g., 'val/images')
        test_path: Test set path (optional)
        class_names: Class names list, e.g., ['person', 'car', 'bicycle']
        output_file: Output YAML file name
    """
    
    # Build full paths
    train_full = os.path.join(dataset_path, train_path)
    val_full = os.path.join(dataset_path, val_path)
    
    # Verify paths exist
    if not os.path.exists(train_full):
        raise FileNotFoundError(f"Training set path does not exist: {train_full}")
    if not os.path.exists(val_full):
        raise FileNotFoundError(f"Validation set path does not exist: {val_full}")
    
    # If class names not provided, try to infer from dataset directory structure
    if class_names is None:
        # Try to infer from labels directory
        labels_dir = os.path.join(dataset_path, train_path.replace('images', 'labels'))
        if os.path.exists(labels_dir):
            print("Attempting to infer classes from label files...")
            # Can add automatic class inference logic here
            class_names = ['class0', 'class1']  # Default values, need manual modification
            print(f"Warning: Using default class names, please manually modify {output_file}")
    
    # Build data configuration
    data_config = {
        'path': dataset_path,  # Dataset root directory
        'train': train_path,  # Training set path (relative to path)
        'val': val_path,  # Validation set path (relative to path)
        'names': {i: name for i, name in enumerate(class_names)},  # Class names dictionary
    }
    
    # If test set exists, add test set path
    if test_path:
        test_full = os.path.join(dataset_path, test_path)
        if os.path.exists(test_full):
            data_config['test'] = test_path
        else:
            print(f"Warning: Test set path does not exist: {test_full}")
    
    # Save as YAML file
    with open(output_file, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"Dataset configuration file created: {output_file}")
    print("\nConfiguration content:")
    print("-" * 40)
    with open(output_file, 'r', encoding='utf-8') as f:
        print(f.read())
    print("-" * 40)
    
    return output_file


def example_create_data_yaml():
    """Create example dataset configuration file"""
    
    print("=" * 60)
    print("Create YOLOv8 Dataset Configuration File")
    print("=" * 60)
    
    # Example configuration
    dataset_path = r'D:\datasets\my_custom_dataset'  # Modify to your dataset path
    train_path = 'train/images'
    val_path = 'val/images'
    class_names = ['person', 'car', 'bicycle', 'dog', 'cat']  # Modify to your classes
    
    try:
        create_data_yaml(
            dataset_path=dataset_path,
            train_path=train_path,
            val_path=val_path,
            class_names=class_names,
            output_file='data.yaml'
        )
    except Exception as e:
        print(f"\nCreation failed: {e}")
        print("\nPlease check:")
        print("1. Whether dataset path is correct")
        print("2. Whether training and validation set directories exist")
        print("3. Whether directory structure conforms to YOLO format")


if __name__ == '__main__':
    example_create_data_yaml()

