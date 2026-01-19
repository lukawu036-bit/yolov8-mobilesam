import cv2
import numpy as np
import torch
from ultralytics import YOLO
from mobile_sam import sam_model_registry, SamPredictor

class YOLOv8_MobileSAM:
    def __init__(self, yolo_model_path='yolov8n.pt', sam_model_path='weights/mobile_sam.pt'):
        """
        Initialize YOLOv8 and MobileSAM models
        
        Args:
            yolo_model_path: YOLOv8 model path (will be downloaded automatically)
            sam_model_path: MobileSAM model path
        """
        # Load YOLOv8 model
        print("Loading YOLOv8 model...")
        self.yolo_model = YOLO(yolo_model_path)
        
        # Load MobileSAM model
        print("Loading MobileSAM model...")
        model_type = "vit_t"  # MobileSAM uses tiny ViT
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        sam = sam_model_registry[model_type](checkpoint=sam_model_path)
        sam.to(device=device)
        sam.eval()
        
        self.sam_predictor = SamPredictor(sam)
        self.device = device
        print(f"Models loaded successfully, using device: {device}")
    
    def detect_and_segment(self, image_path, conf_threshold=0.25, save_path=None):
        """
        Detect objects and perform segmentation
        
        Args:
            image_path: Input image path
            conf_threshold: YOLOv8 detection confidence threshold
            save_path: Path to save result image (optional)
        
        Returns:
            results: Dictionary containing detection and segmentation results
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 1. Object detection using YOLOv8
        print("Performing object detection...")
        yolo_results = self.yolo_model(image_rgb, conf=conf_threshold)
        
        # 2. Set image for MobileSAM
        self.sam_predictor.set_image(image_rgb)
        
        # 3. Prepare result image
        result_image = image.copy()
        all_masks = []
        
        # 4. Segment each detected object
        boxes = yolo_results[0].boxes
        if len(boxes) == 0:
            print("No objects detected")
            return None
        
        print(f"Detected {len(boxes)} objects, starting segmentation...")
        
        for i, box in enumerate(boxes):
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            class_name = self.yolo_model.names[cls]
            
            print(f"  Processing object {i+1}: {class_name} (confidence: {conf:.2f})")
            
            # Convert bounding box to MobileSAM format
            input_box = np.array([x1, y1, x2, y2])
            
            # Perform segmentation using MobileSAM
            masks, scores, logits = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],
                multimask_output=False,
            )
            
            # Get best mask
            mask = masks[0]
            all_masks.append({
                'mask': mask,
                'box': [x1, y1, x2, y2],
                'class': class_name,
                'confidence': conf,
                'score': scores[0]
            })
            
            # Draw on result image
            # Draw bounding box
            cv2.rectangle(result_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name} {conf:.2f}"
            cv2.putText(result_image, label, (int(x1), int(y1) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw segmentation mask (semi-transparent)
            color = np.random.randint(0, 255, 3).tolist()
            mask_image = result_image.copy()
            mask_image[mask] = color
            result_image = cv2.addWeighted(result_image, 0.7, mask_image, 0.3, 0)
        
        # Save results
        if save_path:
            cv2.imwrite(save_path, result_image)
            print(f"Results saved to: {save_path}")
        
        return {
            'image': result_image,
            'masks': all_masks,
            'yolo_results': yolo_results
        }
    
    def detect_and_segment_video(self, video_path, output_path=None, conf_threshold=0.25):
        """
        Process video file
        
        Args:
            video_path: Input video path
            output_path: Output video path (optional)
            conf_threshold: Detection confidence threshold
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            print(f"Processing frame {frame_count}...")
            
            # Convert color space
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # YOLOv8 detection
            yolo_results = self.yolo_model(frame_rgb, conf=conf_threshold)
            
            # Set image for MobileSAM
            self.sam_predictor.set_image(frame_rgb)
            
            # Process each detection result
            boxes = yolo_results[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                input_box = np.array([x1, y1, x2, y2])
                
                # MobileSAM segmentation
                masks, _, _ = self.sam_predictor.predict(
                    box=input_box[None, :],
                    multimask_output=False,
                )
                
                # Draw results
                mask = masks[0]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                
                color = np.random.randint(0, 255, 3).tolist()
                mask_image = frame.copy()
                mask_image[mask] = color
                frame = cv2.addWeighted(frame, 0.7, mask_image, 0.3, 0)
            
            if output_path:
                out.write(frame)
        
        cap.release()
        if output_path:
            out.release()
        print(f"Video processing completed, processed {frame_count} frames")


def main():
    """
    Main function example
    """
    # Initialize models
    detector = YOLOv8_MobileSAM(
        yolo_model_path='yolov8n.pt',  # Will be downloaded automatically
        sam_model_path='weights/mobile_sam.pt'  # Need to download model file first
    )
    
    # Process single image
    # Note: Replace 'your_image.jpg' with actual image path
    image_path = 'test_image.jpg'  # Modify to your image path
    if os.path.exists(image_path):
        results = detector.detect_and_segment(
            image_path=image_path,
            conf_threshold=0.25,
            save_path='result.jpg'
        )
        
        if results:
            print(f"\nProcessing completed! Detected {len(results['masks'])} objects")
            for i, mask_info in enumerate(results['masks']):
                print(f"  Object {i+1}: {mask_info['class']} (confidence: {mask_info['confidence']:.2f})")
    else:
        print(f"Image file does not exist: {image_path}")
        print("Please place the image file in the current directory, or modify the image_path variable")


if __name__ == '__main__':
    import os
    main()

