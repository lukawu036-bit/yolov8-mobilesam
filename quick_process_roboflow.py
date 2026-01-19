"""
Quick Process Roboflow Dataset (Simplified Version)
Directly specify zip file path
"""
import os
import zipfile
import yaml
from pathlib import Path
import sys

def process_roboflow_zip(zip_path, extract_to=None, copy_yaml=True):
    """
    Quick process Roboflow zip file
    
    Args:
        zip_path: Zip file path
        extract_to: Extraction directory (default: current directory)
        copy_yaml: Whether to copy data.yaml to current directory
    """
    # Check file
    if not os.path.exists(zip_path):
        print(f"Error: File does not exist: {zip_path}")
        return None
    
    # Extract
    if extract_to is None:
        extract_to = os.getcwd()
    
    zip_name = Path(zip_path).stem
    extract_path = os.path.join(extract_to, zip_name)
    
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print(f"Extraction completed: {extract_path}")
    
    # Find data.yaml
    data_yaml_path = None
    for root, dirs, files in os.walk(extract_path):
        if 'data.yaml' in files:
            data_yaml_path = os.path.join(root, 'data.yaml')
            break
    
    if data_yaml_path:
        print(f"Found configuration file: {data_yaml_path}")
        
        # Read and display information
        try:
            with open(data_yaml_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            print("\nDataset information:")
            if 'names' in data:
                names = data['names']
                # Handle names being either list or dict
                if isinstance(names, dict):
                    names_list = list(names.values())
                elif isinstance(names, list):
                    names_list = names
                else:
                    names_list = [str(names)]
                print(f"  Classes: {names_list}")
            if 'nc' in data:
                print(f"  Number of classes: {data['nc']}")
        except Exception as e:
            print(f"Failed to read configuration file: {e}")
        
        # Copy to current directory
        if copy_yaml:
            dest_yaml = os.path.join(os.getcwd(), 'data.yaml')
            try:
                import shutil
                shutil.copy2(data_yaml_path, dest_yaml)
                print(f"\n✅ Copied data.yaml to project directory")
                print(f"   Now you can directly run: python train_yolo.py")
            except Exception as e:
                print(f"Copy failed: {e}")
                print(f"Please manually use configuration file: {data_yaml_path}")
    else:
        print("\n⚠️  data.yaml not found, please check dataset format")
    
    return extract_path, data_yaml_path


def main():
    if len(sys.argv) > 1:
        zip_path = sys.argv[1]
    else:
        zip_path = input("Enter zip file path: ").strip().strip('"')
    
    if not zip_path:
        print("Error: File path not provided")
        print("Usage: python quick_process_roboflow.py <zip_file_path>")
        return
    
    process_roboflow_zip(zip_path)


if __name__ == '__main__':
    main()

