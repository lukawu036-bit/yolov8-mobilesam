"""
Quick Start Script - Simplest Usage Example
"""
import os
from yolo_mobilesam import YOLOv8_MobileSAM

def main():
    print("=" * 60)
    print("YOLOv8 + MobileSAM Quick Start")
    print("=" * 60)
    
    # Check model files
    if not os.path.exists('weights/mobile_sam.pt'):
        print("\nWarning: MobileSAM model file not found!")
        print("Please run first: python download_models.py")
        print("Or manually download model file to weights/mobile_sam.pt")
        return
    
    # Initialize model (YOLOv8 model will be downloaded automatically on first run)
    print("\nInitializing models...")
    try:
        detector = YOLOv8_MobileSAM(
            yolo_model_path='yolov8n.pt',  # Use nano model (smallest and fastest)
            sam_model_path='weights/mobile_sam.pt'
        )
    except Exception as e:
        print(f"Model initialization failed: {e}")
        return
    
    # Prompt user to enter image path
    print("\n" + "=" * 60)
    print("Please place test image in current directory, or enter image path")
    print("=" * 60)
    
    # Try common test image names
    test_images = ['test_image.jpg', 'test.jpg', 'image.jpg', 'test.png', 'image.png']
    image_path = None
    
    for img in test_images:
        if os.path.exists(img):
            image_path = img
            break
    
    if not image_path:
        # If not found, ask user to input
        image_path = input("\nEnter image path (or press Enter to skip): ").strip()
        if not image_path or not os.path.exists(image_path):
            print("Image file not found, please place image in current directory and run again")
            return
    
    print(f"\nProcessing image: {image_path}")
    
    # Process image
    try:
        results = detector.detect_and_segment(
            image_path=image_path,
            conf_threshold=0.25,  # Detection confidence threshold
            save_path='result.jpg'  # Save result
        )
        
        if results:
            print(f"\n✅ Processing completed!")
            print(f"   Detected {len(results['masks'])} objects")
            print(f"   Results saved to: result.jpg")
            
            print("\nDetected objects:")
            for i, mask_info in enumerate(results['masks'], 1):
                print(f"   {i}. {mask_info['class']} (confidence: {mask_info['confidence']:.2f})")
        else:
            print("\nNo objects detected")
            
    except Exception as e:
        print(f"\nProcessing failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

