"""
Use custom trained YOLOv8 model for detection and segmentation
"""
from yolo_mobilesam import YOLOv8_MobileSAM
import os

def use_custom_yolo_model(
    custom_model_path,  # Custom trained model path
    sam_model_path='weights/mobile_sam.pt',
    image_path='test_image.jpg',
    conf_threshold=0.25,
    save_path='result_custom.jpg',
):
    """
    Use custom trained YOLOv8 model
    
    Args:
        custom_model_path: Custom model path (e.g., 'runs/detect/custom_yolo/weights/best.pt')
        sam_model_path: MobileSAM model path
        image_path: Input image path
        conf_threshold: Detection confidence threshold
        save_path: Save result path
    """
    
    # Check model file
    if not os.path.exists(custom_model_path):
        raise FileNotFoundError(f"Model file does not exist: {custom_model_path}")
    
    print(f"Using custom model: {custom_model_path}")
    
    # Initialize detector (using custom model)
    detector = YOLOv8_MobileSAM(
        yolo_model_path=custom_model_path,  # Use custom trained model
        sam_model_path=sam_model_path
    )
    
    # Process image
    if not os.path.exists(image_path):
        print(f"Warning: Image file does not exist: {image_path}")
        return None
    
    results = detector.detect_and_segment(
        image_path=image_path,
        conf_threshold=conf_threshold,
        save_path=save_path
    )
    
    if results:
        print(f"\nProcessing completed! Detected {len(results['masks'])} objects")
        for i, mask_info in enumerate(results['masks'], 1):
            print(f"  Object {i}: {mask_info['class']} (confidence: {mask_info['confidence']:.2f})")
    
    return results


def main():
    """Main function example"""
    print("=" * 60)
    print("Use Custom Trained YOLOv8 Model")
    print("=" * 60)
    
    # Example: Use trained model
    # Modify to your actual model path
    custom_model_path = 'runs/detect/custom_yolo/weights/best.pt'
    
    if os.path.exists(custom_model_path):
        use_custom_yolo_model(
            custom_model_path=custom_model_path,
            image_path='test_image.jpg',
            conf_threshold=0.25,
            save_path='result_custom.jpg'
        )
    else:
        print(f"Model file does not exist: {custom_model_path}")
        print("\nPlease train model first:")
        print("1. Prepare dataset (use prepare_dataset.py)")
        print("2. Create dataset configuration (use create_data_yaml.py)")
        print("3. Train model (use train_yolo.py)")
        print("4. Then use this script to test the trained model")


if __name__ == '__main__':
    main()

