"""
YOLOv8 + MobileSAM Usage Examples
"""
import os
from yolo_mobilesam import YOLOv8_MobileSAM

def example_image():
    """Single image processing example"""
    print("=" * 50)
    print("Example 1: Process Single Image")
    print("=" * 50)
    
    # Initialize model
    detector = YOLOv8_MobileSAM(
        yolo_model_path='yolov8n.pt',  # Will be downloaded automatically
        sam_model_path='weights/mobile_sam.pt'
    )
    
    # Process image (modify to your image path)
    image_path = 'test_image.jpg'
    
    if not os.path.exists(image_path):
        print(f"Warning: Image file does not exist: {image_path}")
        print("Please place test image in current directory, or modify image_path variable")
        return
    
    results = detector.detect_and_segment(
        image_path=image_path,
        conf_threshold=0.25,  # Detection confidence threshold
        save_path='result.jpg'  # Save result
    )
    
    if results:
        print(f"\nProcessing completed! Detected {len(results['masks'])} objects")
        for i, mask_info in enumerate(results['masks']):
            print(f"  Object {i+1}: {mask_info['class']}")
            print(f"    Confidence: {mask_info['confidence']:.2f}")
            print(f"    Segmentation score: {mask_info['score']:.2f}")
            print(f"    Bounding box: {mask_info['box']}")


def example_video():
    """Video processing example"""
    print("=" * 50)
    print("Example 2: Process Video")
    print("=" * 50)
    
    # Initialize model
    detector = YOLOv8_MobileSAM(
        yolo_model_path='yolov8n.pt',
        sam_model_path='weights/mobile_sam.pt'
    )
    
    # Process video (modify to your video path)
    video_path = 'test_video.mp4'
    
    if not os.path.exists(video_path):
        print(f"Warning: Video file does not exist: {video_path}")
        print("Please place test video in current directory, or modify video_path variable")
        return
    
    detector.detect_and_segment_video(
        video_path=video_path,
        output_path='output_video.mp4',
        conf_threshold=0.25
    )


def example_custom_settings():
    """Custom settings example"""
    print("=" * 50)
    print("Example 3: Custom Settings")
    print("=" * 50)
    
    # Use different YOLOv8 models
    # yolov8n.pt - nano (smallest and fastest)
    # yolov8s.pt - small
    # yolov8m.pt - medium
    # yolov8l.pt - large
    # yolov8x.pt - extra large (most accurate)
    
    detector = YOLOv8_MobileSAM(
        yolo_model_path='yolov8s.pt',  # Use small model
        sam_model_path='weights/mobile_sam.pt'
    )
    
    image_path = 'test_image.jpg'
    if os.path.exists(image_path):
        # Use higher confidence threshold, only detect high confidence objects
        results = detector.detect_and_segment(
            image_path=image_path,
            conf_threshold=0.5,  # Increase threshold
            save_path='result_high_conf.jpg'
        )


if __name__ == '__main__':
    # Run image processing example
    example_image()
    
    # Uncomment below if you need to process video
    # example_video()
    
    # Uncomment below if you need custom settings
    # example_custom_settings()

