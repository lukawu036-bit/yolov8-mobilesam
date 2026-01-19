"""
Use trained YOLOv8 model + MobileSAM for detection and segmentation
Output cropped images for each detected object
"""
import cv2
import numpy as np
import os
from yolo_mobilesam import YOLOv8_MobileSAM

def detect_segment_and_crop(
    custom_model_path='runs/detect/custom_yolo4/weights/best.pt',
    sam_model_path='weights/mobile_sam.pt',
    image_path='test_image.jpg',
    conf_threshold=0.25,
    output_dir='cropped_objects',
    save_annotated=True,
    save_individual=True,
):
    """
    Detect, segment and save cropped objects
    
    Args:
        custom_model_path: Trained YOLOv8 model path
        sam_model_path: MobileSAM model path
        image_path: Input image path
        conf_threshold: Detection confidence threshold
        output_dir: Output directory
        save_annotated: Whether to save annotated full image
        save_individual: Whether to save cropped images for each object
    """
    
    # Check model files
    if not os.path.exists(custom_model_path):
        raise FileNotFoundError(f"Model file does not exist: {custom_model_path}")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("YOLOv8 + MobileSAM Detection and Segmentation")
    print("=" * 60)
    print(f"Using model: {custom_model_path}")
    print(f"Input image: {image_path}")
    print(f"Output directory: {output_dir}")
    
    # Initialize detector
    detector = YOLOv8_MobileSAM(
        yolo_model_path=custom_model_path,
        sam_model_path=sam_model_path
    )
    
    # Read original image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Perform detection and segmentation
    results = detector.detect_and_segment(
        image_path=image_path,
        conf_threshold=conf_threshold,
        save_path=None  # Save later
    )
    
    if not results or len(results['masks']) == 0:
        print("No objects detected")
        return
    
    print(f"\nDetected {len(results['masks'])} objects")
    
    # Save annotated full image
    if save_annotated:
        annotated_path = os.path.join(output_dir, 'annotated_result.jpg')
        cv2.imwrite(annotated_path, results['image'])
        print(f"\n✅ Annotated image saved: {annotated_path}")
    
    # Save cropped images for each object
    if save_individual:
        print("\nSaving cropped images for each object...")
        
        for i, mask_info in enumerate(results['masks'], 1):
            mask = mask_info['mask']
            class_name = mask_info['class']
            conf = mask_info['confidence']
            x1, y1, x2, y2 = mask_info['box']
            
            # Create image containing only this object (using mask)
            # Method 1: Extract object using mask (preserve original background, but only show object region)
            cropped_with_mask = image.copy()
            # Set areas outside mask to black or transparent
            cropped_with_mask[~mask] = [0, 0, 0]  # Background set to black
            
            # Method 2: Crop bounding box region (includes background)
            x1_int, y1_int = int(x1), int(y1)
            x2_int, y2_int = int(x2), int(y2)
            cropped_box = image[y1_int:y2_int, x1_int:x2_int].copy()
            
            # Method 3: Crop bounding box region and apply mask (object only, transparent background)
            # Create image with alpha channel
            cropped_masked = image[y1_int:y2_int, x1_int:x2_int].copy()
            mask_cropped = mask[y1_int:y2_int, x1_int:x2_int]
            # Set areas outside mask to transparent (need to convert to RGBA)
            cropped_rgba = cv2.cvtColor(cropped_masked, cv2.COLOR_BGR2BGRA)
            cropped_rgba[~mask_cropped] = [0, 0, 0, 0]  # Transparent background
            
            # Save different versions
            base_name = f"{i:02d}_{class_name}_{conf:.2f}"
            
            # Save full image with mask (black background)
            mask_path = os.path.join(output_dir, f"{base_name}_masked.jpg")
            cv2.imwrite(mask_path, cropped_with_mask)
            
            # Save bounding box crop (includes background)
            box_path = os.path.join(output_dir, f"{base_name}_box.jpg")
            cv2.imwrite(box_path, cropped_box)
            
            # Save PNG with transparent background (object only)
            transparent_path = os.path.join(output_dir, f"{base_name}_transparent.png")
            cv2.imwrite(transparent_path, cropped_rgba)
            
            print(f"   Object {i}: {class_name} (confidence: {conf:.2f})")
            print(f"     - Masked version: {mask_path}")
            print(f"     - Bounding box version: {box_path}")
            print(f"     - Transparent background version: {transparent_path}")
    
    print(f" All results saved to: {output_dir}")
    return results


def batch_process_images(
    custom_model_path='runs/detect/custom_yolo4/weights/best.pt',
    sam_model_path='weights/mobile_sam.pt',
    input_dir='test_images',
    output_base_dir='results',
    conf_threshold=0.25,
):
    """
    Batch process images
    
    Args:
        custom_model_path: Trained model path
        sam_model_path: MobileSAM model path
        input_dir: Input image directory
        output_base_dir: Output base directory
        conf_threshold: Detection confidence threshold
    """
    
    if not os.path.exists(input_dir):
        print(f"Input directory does not exist: {input_dir}")
        return
    
    # Supported image formats
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    # Get all image files
    image_files = [f for f in os.listdir(input_dir) 
                   if any(f.lower().endswith(ext) for ext in image_extensions)]
    
    if len(image_files) == 0:
        print(f"No image files found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Initialize detector (only once)
    detector = YOLOv8_MobileSAM(
        yolo_model_path=custom_model_path,
        sam_model_path=sam_model_path
    )
    
    # Process each image
    for img_file in image_files:
        img_path = os.path.join(input_dir, img_file)
        img_name = os.path.splitext(img_file)[0]
        output_dir = os.path.join(output_base_dir, img_name)
        
        print(f"\nProcessing: {img_file}")
        try:
            detect_segment_and_crop(
                custom_model_path=custom_model_path,
                sam_model_path=sam_model_path,
                image_path=img_path,
                conf_threshold=conf_threshold,
                output_dir=output_dir,
                save_annotated=True,
                save_individual=True,
            )
        except Exception as e:
            print(f"Error processing {img_file}: {e}")


def main():
    """Main function"""
    print("=" * 60)
    print("YOLOv8 + MobileSAM Detection and Segmentation Tool")
    print("=" * 60)
    
    # Use trained model
    custom_model_path = 'runs/detect/custom_yolo4/weights/best.pt'
    
    # Check if model exists
    if not os.path.exists(custom_model_path):
        print(f"Model file does not exist: {custom_model_path}")
        print("Please modify custom_model_path to your actual model path")
        return
    
    # Example 1: Process single image
    image_path = input("\nEnter image path (or press Enter to use default): ").strip()
    if not image_path:
        # Try to find test images
        test_images = ['test_image.jpg', 'test.jpg', 'image.jpg']
        image_path = None
        for img in test_images:
            if os.path.exists(img):
                image_path = img
                break
        
        if not image_path:
            print("Test image not found, please enter path manually")
            return
    
    if not os.path.exists(image_path):
        print(f"Image file does not exist: {image_path}")
        return
    
    # Process image
    try:
        detect_segment_and_crop(
            custom_model_path=custom_model_path,
            image_path=image_path,
            conf_threshold=0.25,  # Can be adjusted as needed
            output_dir='cropped_objects',
            save_annotated=True,
            save_individual=True,
        )
    except Exception as e:
        print(f"Processing failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()