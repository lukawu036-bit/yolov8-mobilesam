"""
YOLOv8 Custom Training Script
"""
from ultralytics import YOLO
import os
import torch

def train_custom_yolo(
    data_yaml='data.yaml',  # Dataset configuration file
    model_size='n',  # Model size: n, s, m, l, x
    epochs=100,  # Number of training epochs
    imgsz=640,  # Image size
    batch=16,  # Batch size
    device='cuda',  # Device: 'cuda', 'cpu', or '0,1' (multi-GPU)
    project='runs/detect',  # Project directory
    name='custom_yolo',  # Experiment name
    resume=False,  # Whether to resume from last checkpoint
):
    """
    Train custom YOLOv8 model
    
    Args:
        data_yaml: Dataset configuration file path
        model_size: Model size ('n', 's', 'm', 'l', 'x')
        epochs: Number of training epochs
        imgsz: Input image size
        batch: Batch size
        device: Training device
        project: Project save directory
        name: Experiment name
        resume: Whether to resume training
    """
    
    # Check dataset configuration file
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Dataset configuration file does not exist: {data_yaml}")
    
    # Select model
    model_name = f'yolov8{model_size}.pt'
    print(f"Using pretrained model: {model_name}")
    
    # Load model (using pretrained weights for transfer learning)
    model = YOLO(model_name)
    
    # Start training
    print(f"\nStarting training...")
    print(f"  Dataset config: {data_yaml}")
    print(f"  Model size: {model_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {imgsz}")
    print(f"  Batch size: {batch}")
    print(f"  Device: {device}")
    
    results = model.train(
        data=data_yaml,  # Dataset configuration file
        epochs=epochs,  # Number of training epochs
        imgsz=imgsz,  # Image size
        batch=batch,  # Batch size
        device=device,  # Device
        project=project,  # Project directory
        name=name,  # Experiment name
        resume=resume,  # Whether to resume training
        # Other optional parameters
        patience=50,  # Early stopping patience (wait how many epochs if validation metrics don't improve)
        save=True,  # Save checkpoints
        save_period=10,  # Save every 10 epochs
        val=True,  # Validate during training
        plots=True,  # Generate training curves
        verbose=True,  # Verbose output
    )
    
    print(f"\nTraining completed!")
    print(f"Best model saved at: {results.save_dir}/weights/best.pt")
    print(f"Last epoch model saved at: {results.save_dir}/weights/last.pt")
    
    return results


def train_from_checkpoint(
    checkpoint_path,  # Checkpoint path
    data_yaml='data.yaml',
    epochs=100,
    resume=True,
):
    """Resume training from checkpoint"""
    model = YOLO(checkpoint_path)
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        resume=resume,
    )
    
    return results


def main():
    """Main function example"""
    
    # Example 1: Basic training
    print("=" * 60)
    print("YOLOv8 Custom Training")
    print("=" * 60)
    
    # Check dataset configuration
    data_yaml = 'data.yaml'
    if not os.path.exists(data_yaml):
        print(f"\nError: Dataset configuration file not found: {data_yaml}")
        print("\nPlease create dataset configuration file first, refer to create_data_yaml.py")
        return
    
    # Start training
    try:
        # Detect device compatibility
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # If using CUDA, check RTX 5090 compatibility
        if device == 'cuda':
            # Check CUDA capability
            if torch.cuda.is_available():
                cuda_cap = torch.cuda.get_device_capability(0)
                cuda_cap_str = f"sm_{cuda_cap[0]}{cuda_cap[1]}"
                
                # RTX 5090 uses sm_120, current PyTorch doesn't support
                if cuda_cap[0] >= 12:  # sm_120 or higher
                    print("⚠️  Detected RTX 5090 or newer GPU (sm_120+)")
                    print("   Current PyTorch doesn't support, automatically switching to CPU mode")
                    print("   Tip: Run python fix_pytorch_rtx5090.py to try installing supported version")
                    device = 'cpu'
                else:
                    # Try to actually use GPU to verify
                    try:
                        test_tensor = torch.zeros(1).cuda()
                        # Try a simple operation
                        result = test_tensor + 1
                        del test_tensor, result
                        torch.cuda.empty_cache()
                        print(f"✅ GPU available and compatible (CUDA {cuda_cap_str})")
                    except RuntimeError as e:
                        if 'no kernel image' in str(e) or 'sm_120' in str(e):
                            print("⚠️  GPU incompatible (RTX 5090 requires newer PyTorch)")
                            print("   Switching to CPU mode for training (slower)")
                            device = 'cpu'
                        else:
                            raise
        
        if device == 'cpu':
            print("💡 Using CPU for training (slower, but can complete training)")
        
        results = train_custom_yolo(
            data_yaml=data_yaml,
            model_size='n',  # Use nano model (fast training)
            epochs=100,  # Number of training epochs
            imgsz=640,  # Image size
            batch=8 if device == 'cpu' else 16,  # CPU uses smaller batch
            device=device,
        )
        
        print("\nTraining completed successfully!")
        print(f"Model saved at: {results.save_dir}")
        
    except Exception as e:
        print(f"\nTraining failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

