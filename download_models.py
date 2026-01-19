"""
Download required model files
"""
import os
import urllib.request

def download_file(url, save_path):
    """Download file"""
    print(f"Downloading: {url}")
    print(f"Saving to: {save_path}")
    
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"Download completed: {save_path}")
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False


def download_mobile_sam():
    """Download MobileSAM model"""
    # Create weights directory
    os.makedirs('weights', exist_ok=True)
    
    # MobileSAM model download URL
    url = "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
    save_path = "weights/mobile_sam.pt"
    
    if os.path.exists(save_path):
        print(f"Model file already exists: {save_path}")
        return True
    
    return download_file(url, save_path)


def main():
    print("=" * 50)
    print("Download Model Files")
    print("=" * 50)
    
    # Download MobileSAM model
    print("\n1. Downloading MobileSAM model...")
    download_mobile_sam()
    
    print("\nNote: YOLOv8 models will be automatically downloaded on first use")
    print("  Available models: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt")


if __name__ == '__main__':
    main()

