"""
Save mask data and crop depth images for AnyGrasp
Get segmentation masks from RGB images, save them for cropping corresponding depth images
"""
import cv2
import numpy as np
import os
import json
import pickle
from pathlib import Path
from yolo_mobilesam import YOLOv8_MobileSAM

def save_mask_data(mask, output_path):
    """
    Save mask data in multiple formats
    
    Args:
        mask: Boolean mask array (H, W)
        output_path: Output path (without extension)
    
    Returns:
        mask_npy_path: .npy file path
    """
    # Method 1: Save as numpy array (recommended, preserves precision)
    mask_npy_path = f"{output_path}.npy"
    np.save(mask_npy_path, mask.astype(np.uint8))
    
    # Method 2: Save as binary image (for visualization)
    mask_image = (mask.astype(np.uint8) * 255)
    cv2.imwrite(f"{output_path}_mask.png", mask_image)
    
    # Method 3: Save as pickle (preserves complete information)
    with open(f"{output_path}.pkl", 'wb') as f:
        pickle.dump(mask, f)
    
    return mask_npy_path


def load_mask_data(mask_path):
    """
    Load mask data
    
    Args:
        mask_path: Mask file path (supports .npy, .pkl, .png)
    
    Returns:
        mask: Boolean mask array
    """
    if mask_path.endswith('.npy'):
        mask = np.load(mask_path).astype(bool)
    elif mask_path.endswith('.pkl'):
        with open(mask_path, 'rb') as f:
            mask = pickle.load(f)
    elif mask_path.endswith('.png') or mask_path.endswith('.jpg'):
        mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask_image > 127).astype(bool)
    else:
        raise ValueError(f"Unsupported mask format: {mask_path}")
    
    return mask


def apply_mask_to_depth(depth_image, mask, fill_value=0):
    """
    Crop depth image using mask
    
    Args:
        depth_image: Depth image (can be single or multi-channel)
        mask: Boolean mask array (H, W)
        fill_value: Fill value outside mask (default 0)
    
    Returns:
        masked_depth: Depth image after applying mask
    """
    if len(depth_image.shape) == 2:
        # Single channel depth image
        masked_depth = depth_image.copy()
        masked_depth[~mask] = fill_value
    elif len(depth_image.shape) == 3:
        # Multi-channel (e.g., RGB-D)
        masked_depth = depth_image.copy()
        masked_depth[~mask] = fill_value
    else:
        raise ValueError(f"Unsupported depth image dimensions: {depth_image.shape}")
    
    return masked_depth


def detect_segment_and_save_masks_for_anygrasp(
    custom_model_path='runs/detect/custom_yolo4/weights/best.pt',
    sam_model_path='weights/mobile_sam.pt',
    rgb_image_path=None,
    depth_image_path=None,
    conf_threshold=0.25,
    output_dir='anygrasp_output',
    save_rgb_crops=True,
    save_depth_crops=True,
):
    """
    Detect, segment and save mask data for AnyGrasp
    
    Args:
        custom_model_path: Trained YOLOv8 model path
        sam_model_path: MobileSAM model path
        rgb_image_path: RGB image path
        depth_image_path: Depth image path (optional, if provided will also crop depth image)
        conf_threshold: Detection confidence threshold
        output_dir: Output directory
        save_rgb_crops: Whether to save RGB cropped images
        save_depth_crops: Whether to save depth image crops
    
    Returns:
        masks_info: Dictionary containing all mask information
    """
    
    if not os.path.exists(custom_model_path):
        raise FileNotFoundError(f"Model file does not exist: {custom_model_path}")
    
    if not os.path.exists(rgb_image_path):
        raise FileNotFoundError(f"RGB image file does not exist: {rgb_image_path}")
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    masks_dir = os.path.join(output_dir, 'masks')
    rgb_crops_dir = os.path.join(output_dir, 'rgb_crops')
    depth_crops_dir = os.path.join(output_dir, 'depth_crops')
    os.makedirs(masks_dir, exist_ok=True)
    
    if save_rgb_crops:
        os.makedirs(rgb_crops_dir, exist_ok=True)
    if save_depth_crops and depth_image_path:
        os.makedirs(depth_crops_dir, exist_ok=True)
    
    print("=" * 60)
    print("YOLOv8 + MobileSAM Detection and Segmentation (AnyGrasp Mode)")
    print("=" * 60)
    print(f"RGB Image: {rgb_image_path}")
    if depth_image_path:
        print(f"Depth Image: {depth_image_path}")
    
    # Initialize detector
    detector = YOLOv8_MobileSAM(
        yolo_model_path=custom_model_path,
        sam_model_path=sam_model_path
    )
    
    # Read RGB image
    rgb_image = cv2.imread(rgb_image_path)
    rgb_image_rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    
    # Read depth image (if provided)
    depth_image = None
    if depth_image_path and os.path.exists(depth_image_path):
        # Try to read depth image (may be 16-bit PNG or other format)
        depth_image = cv2.imread(depth_image_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if depth_image is None:
            print(f"Warning: Cannot read depth image {depth_image_path}")
        else:
            print(f"Depth image shape: {depth_image.shape}, dtype: {depth_image.dtype}")
    
    # Perform detection and segmentation
    results = detector.detect_and_segment(
        image_path=rgb_image_path,
        conf_threshold=conf_threshold,
        save_path=None
    )
    
    if not results or len(results['masks']) == 0:
        print("No objects detected")
        return None
    
    print(f"\nDetected {len(results['masks'])} objects")
    
    # Save all mask information
    masks_info = {
        'rgb_image_path': rgb_image_path,
        'depth_image_path': depth_image_path if depth_image_path else None,
        'image_shape': rgb_image.shape[:2],  # (height, width)
        'num_objects': len(results['masks']),
        'objects': []
    }
    
    # Process each object
    for i, mask_info in enumerate(results['masks'], 1):
        mask = mask_info['mask']
        class_name = mask_info['class']
        conf = mask_info['confidence']
        x1, y1, x2, y2 = mask_info['box']
        
        base_name = f"{i:02d}_{class_name}_{conf:.2f}"
        
        # 1. Save mask data
        mask_file_path = os.path.join(masks_dir, f"{base_name}_mask")
        mask_npy_path = save_mask_data(mask, mask_file_path)
        print(f"\n✅ Object {i}: {class_name} (confidence: {conf:.2f})")
        print(f"   Mask saved: {mask_npy_path}")
        
        # 2. Save RGB cropped image
        if save_rgb_crops:
            # Extract RGB image using mask
            rgb_cropped = rgb_image.copy()
            rgb_cropped[~mask] = [0, 0, 0]
            rgb_crop_path = os.path.join(rgb_crops_dir, f"{base_name}_rgb.png")
            cv2.imwrite(rgb_crop_path, rgb_cropped)
            print(f"   RGB crop: {rgb_crop_path}")
        
        # 3. Crop depth image using mask
        if save_depth_crops and depth_image is not None:
            # Check if depth image size matches
            if depth_image.shape[:2] != mask.shape:
                print(f"   Warning: Depth image size {depth_image.shape[:2]} does not match mask size {mask.shape}")
                print(f"   Resizing mask...")
                # Resize mask to match depth image
                mask_resized = cv2.resize(
                    mask.astype(np.uint8), 
                    (depth_image.shape[1], depth_image.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            else:
                mask_resized = mask
            
            # Apply mask to depth image
            depth_cropped = apply_mask_to_depth(depth_image, mask_resized, fill_value=0)
            
            # Save depth image crop
            depth_crop_path = os.path.join(depth_crops_dir, f"{base_name}_depth.png")
            
            # Choose save method based on depth image type
            if depth_image.dtype == np.uint16:
                # 16-bit depth image
                cv2.imwrite(depth_crop_path, depth_cropped)
            else:
                # 8-bit or other format
                cv2.imwrite(depth_crop_path, depth_cropped)
            
            # Also save as numpy format (preserves original depth values)
            depth_npy_path = os.path.join(depth_crops_dir, f"{base_name}_depth.npy")
            np.save(depth_npy_path, depth_cropped)
            
            print(f"   Depth crop: {depth_crop_path}")
            print(f"   Depth data (numpy): {depth_npy_path}")
        
        # Save object information
        obj_info = {
            'index': i,
            'class': class_name,
            'confidence': float(conf),
            'box': [float(x1), float(y1), float(x2), float(y2)],
            'mask_file': mask_npy_path,
        }
        masks_info['objects'].append(obj_info)
    
    # Save mask information JSON
    info_json_path = os.path.join(output_dir, 'masks_info.json')
    with open(info_json_path, 'w', encoding='utf-8') as f:
        json.dump(masks_info, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Mask information saved: {info_json_path}")
    
    print(f"\n✅ All results saved to: {output_dir}")
    return masks_info


def apply_masks_to_depth_batch(
    masks_info_path,
    depth_image_path,
    output_dir='anygrasp_depth_crops',
):
    """
    Batch crop depth images using saved mask information
    
    Args:
        masks_info_path: Mask information JSON file path
        depth_image_path: Depth image path
        output_dir: Output directory
    """
    # Load mask information
    with open(masks_info_path, 'r', encoding='utf-8') as f:
        masks_info = json.load(f)
    
    # Read depth image
    depth_image = cv2.imread(depth_image_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if depth_image is None:
        raise ValueError(f"Cannot read depth image: {depth_image_path}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Using masks to crop depth image: {depth_image_path}")
    print(f"Found masks for {masks_info['num_objects']} objects")
    
    for obj_info in masks_info['objects']:
        # Load mask
        mask_path = obj_info['mask_file']
        mask = load_mask_data(mask_path)
        
        # Check size
        if depth_image.shape[:2] != mask.shape:
            print(f"Resizing mask to match depth image...")
            mask = cv2.resize(
                mask.astype(np.uint8),
                (depth_image.shape[1], depth_image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        
        # Apply mask
        depth_cropped = apply_mask_to_depth(depth_image, mask)
        
        # Save
        base_name = f"{obj_info['index']:02d}_{obj_info['class']}_{obj_info['confidence']:.2f}"
        depth_crop_path = os.path.join(output_dir, f"{base_name}_depth.png")
        depth_npy_path = os.path.join(output_dir, f"{base_name}_depth.npy")
        
        cv2.imwrite(depth_crop_path, depth_cropped)
        np.save(depth_npy_path, depth_cropped)
        
        print(f"✅ {obj_info['class']}: {depth_crop_path}")


def main():
    """Main function"""
    print("=" * 60)
    print("YOLOv8 + MobileSAM Detection and Segmentation (AnyGrasp Mode)")
    print("=" * 60)
    
    # Use trained model
    custom_model_path = 'runs/detect/custom_yolo4/weights/best.pt'
    
    # Check if model exists
    if not os.path.exists(custom_model_path):
        print(f"Model file does not exist: {custom_model_path}")
        print("Please modify custom_model_path to your actual model path")
        return
    
    # Get input
    rgb_path = input("\nEnter RGB image path: ").strip().strip('"').strip("'")
    depth_path = input("Enter depth image path (optional, press Enter to skip): ").strip().strip('"').strip("'")
    
    if not rgb_path or not os.path.exists(rgb_path):
        print("Invalid RGB image path")
        return
    
    if not depth_path:
        depth_path = None
    elif not os.path.exists(depth_path):
        print(f"Warning: Invalid depth image path: {depth_path}, will only process RGB image")
        depth_path = None
    
    try:
        masks_info = detect_segment_and_save_masks_for_anygrasp(
            custom_model_path=custom_model_path,
            rgb_image_path=rgb_path,
            depth_image_path=depth_path,
            conf_threshold=0.25,
            output_dir='anygrasp_output',
            save_rgb_crops=True,
            save_depth_crops=True if depth_path else False,
        )
        
        print("\n" + "=" * 60)
        print("Processing completed!")
        print("=" * 60)
        print("\nOutput file structure:")
        print("  anygrasp_output/")
        print("    ├── masks/              # Mask data (.npy, .png, .pkl)")
        print("    ├── rgb_crops/          # RGB cropped images")
        if depth_path:
            print("    ├── depth_crops/      # Depth image crops")
        print("    └── masks_info.json     # Metadata for all masks")
        print("\nYou can use saved mask data to crop other depth images later:")
        print("  from detect_for_anygrasp import apply_masks_to_depth_batch")
        print(f"  apply_masks_to_depth_batch('anygrasp_output/masks_info.json', 'your_depth.png')")
        
    except Exception as e:
        print(f"Processing failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()



