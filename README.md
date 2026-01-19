# YOLOv8 + MobileSAM Object Detection and Segmentation Project

This project implements object detection using YOLOv8, followed by precise segmentation of detected objects using MobileSAM.

## Features

- **YOLOv8 Object Detection**: Fast and accurate object detection in images
- **MobileSAM Precise Segmentation**: Pixel-level precise segmentation of detected objects
- **Image Processing**: Support for single image processing
- **Video Processing**: Support for video file processing
- **GPU Acceleration**: Automatic GPU usage (if available)

## Prerequisites

1. **Install Python 3.8 or higher**
   - Download and install from [Python official website](https://www.python.org/downloads/)
   - Check "Add Python to PATH" during installation

2. **Install Anaconda or Miniconda** (Recommended)
   - Download: https://www.anaconda.com/download
   - Or Miniconda: https://docs.conda.io/en/latest/miniconda.html

## Environment Setup

### Method 1: Using Conda (Recommended)

```powershell
# Create conda environment
conda create -n yolov8_mobilesam python=3.10 -y
conda activate yolov8_mobilesam

# Install PyTorch (choose based on your CUDA version)
# CPU version:
conda install pytorch torchvision torchaudio cpuonly -c pytorch

# CUDA 11.8 version:
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install -r requirements.txt

# Install MobileSAM (requires Git or manual download)
# Method A: Using Git
conda install -c conda-forge git -y
pip install git+https://github.com/ChaoningZhang/MobileSAM.git

# Method B: Manual download (no Git required)
Invoke-WebRequest -Uri "https://github.com/ChaoningZhang/MobileSAM/archive/refs/heads/master.zip" -OutFile "MobileSAM.zip"
Expand-Archive -Path "MobileSAM.zip" -DestinationPath "." -Force
cd MobileSAM-master
pip install -e .
cd ..
```

### Method 2: Using Python venv

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows PowerShell)
venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Download Model Files

Run the following command to download the MobileSAM model:

```bash
python download_models.py
```

Or download manually:
```powershell
New-Item -ItemType Directory -Force -Path "weights"
Invoke-WebRequest -Uri "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt" -OutFile "weights\mobile_sam.pt"
```

**Note**: YOLOv8 models will be automatically downloaded on first use.

## Usage

### 1. Basic Usage

```python
from yolo_mobilesam import YOLOv8_MobileSAM

# Initialize model
detector = YOLOv8_MobileSAM()

# Process image
results = detector.detect_and_segment(
    image_path='your_image.jpg',
    conf_threshold=0.25,
    save_path='result.jpg'
)
```

### 2. Run Example

```bash
# Run example code
python example_usage.py
```

### 3. Process Video

```python
detector = YOLOv8_MobileSAM()
detector.detect_and_segment_video(
    video_path='your_video.mp4',
    output_path='output_video.mp4',
    conf_threshold=0.25
)
```

### 4. Save Masks and Crop Depth Images for AnyGrasp

If used for robotic grasping tasks (e.g., AnyGrasp), use `detect_for_anygrasp.py`:

```bash
python detect_for_anygrasp.py
```

Then input:
- RGB image path
- Depth image path (optional)

This script will:
- Detect objects in RGB images
- Segment each object using MobileSAM
- **Save mask data** (.npy, .png, .pkl formats)
- **Crop corresponding depth images** using masks
- Save all mask information to JSON file

**Output Structure**:
```
anygrasp_output/
├── masks/              # Mask data (.npy, .png, .pkl)
├── rgb_crops/         # RGB cropped images
├── depth_crops/       # Depth image crops (if depth image provided)
└── masks_info.json    # Metadata for all masks
```

**Using saved masks later**:
```python
from detect_for_anygrasp import apply_masks_to_depth_batch

# Use saved masks to crop new depth images
apply_masks_to_depth_batch(
    masks_info_path='anygrasp_output/masks_info.json',
    depth_image_path='new_depth_image.png',
    output_dir='depth_crops_output'
)
```

## File Description

### Core Files
- `yolo_mobilesam.py`: Main detection and segmentation class
- `example_usage.py`: Example usage code
- `download_models.py`: Script to download model files
- `quick_start.py`: Quick start script

### Training Related Files
- `train_yolo.py`: YOLOv8 custom training script
- `process_roboflow_dataset.py`: Process Roboflow dataset (detailed version)
- `quick_process_roboflow.py`: Quick process Roboflow dataset (simplified version)
- `create_data_yaml.py`: Create dataset configuration file
- `prepare_dataset.py`: Dataset preparation tool
- `use_custom_model.py`: Use custom trained model
- `detect_and_crop.py`: Detect, segment and output cropped object images (recommended)
- `detect_for_anygrasp.py`: Save mask data and crop depth images for AnyGrasp (recommended for robotic grasping)

### Configuration Files
- `requirements.txt`: Python dependency list

## YOLOv8 Model Selection

- `yolov8n.pt`: nano (smallest and fastest, suitable for real-time applications)
- `yolov8s.pt`: small (balanced speed and accuracy)
- `yolov8m.pt`: medium (better accuracy)
- `yolov8l.pt`: large (high accuracy)
- `yolov8x.pt`: extra large (highest accuracy, slower)

## Notes

- Ensure Python 3.8+ is installed
- YOLOv8 models will be automatically downloaded on first run
- MobileSAM model needs to be downloaded manually (run `python download_models.py`)
- MobileSAM requires `timm` library, if missing run: `pip install timm`
- If using GPU, ensure CUDA and corresponding PyTorch version are installed
- New GPUs like RTX 5090 may require PyTorch Nightly cu130 version (refer to `fix_pytorch_rtx5090.py`)
- Processing large images or videos may take a long time

## Common Issues

### 1. MobileSAM module not found
Ensure MobileSAM is properly installed, refer to the Environment Setup section.

### 2. Model file not found
Run `python download_models.py` to download model files.

### 3. GPU not available
Check if CUDA-enabled PyTorch version is correctly installed.

### 4. Missing timm module
Run `pip install timm` to install MobileSAM dependencies.

### 5. New GPUs like RTX 5090 incompatible
RTX 5090 uses sm_120, requires PyTorch Nightly cu130 version:
```bash
python fix_pytorch_rtx5090.py
```
Select option 1 to install Nightly version, or use CPU training.

## Training Custom YOLOv8 Model

If you want to train a YOLOv8 model on your own dataset, follow these steps:

### Quick Start: Using Roboflow Dataset

If you downloaded a YOLOv8 format dataset (zip file) from [Roboflow](https://roboflow.com/), you can use it directly:

#### Method 1: Quick Processing (Recommended)

```bash
# Directly specify zip file path
python quick_process_roboflow.py your_dataset.zip
```

Or run interactively:
```bash
python quick_process_roboflow.py
# Then input zip file path
```

This script will:
- Automatically extract zip file
- Find and validate `data.yaml` configuration file
- Automatically copy `data.yaml` to project directory
- Display dataset information (classes, counts, etc.)

#### Method 2: Detailed Processing (with validation)

```bash
python process_roboflow_dataset.py
```

This script will:
- Extract dataset
- Validate dataset structure
- Count files
- Fix configuration file paths
- Provide detailed information and suggestions

After processing, run training directly:
```bash
python train_yolo.py
```

### 1. Prepare Dataset (Manual Preparation)

Dataset needs to be organized in YOLO format:

```
dataset/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels/
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
├── val/
│   ├── images/
│   └── labels/
└── test/  (optional)
    ├── images/
    └── labels/
```

**Annotation Format** (YOLO format):
- Each image corresponds to a `.txt` label file
- One object per line: `class_id center_x center_y width height`
- All coordinates are normalized (0-1)

Example label file (`image1.txt`):
```
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.1 0.2
```

### 2. Use Dataset Preparation Tool

If you have original images and annotations, use `prepare_dataset.py` to automatically organize the dataset:

```python
python prepare_dataset.py
```

Modify the paths in the script to your actual dataset paths.

### 3. Create Dataset Configuration File

Run `create_data_yaml.py` to create dataset configuration file:

```python
python create_data_yaml.py
```

This generates `data.yaml` file containing:
- Dataset path
- Training and validation set paths
- Class names

### 4. Start Training

Run training script:

```bash
python train_yolo.py
```

Training parameters can be modified in `train_yolo.py`:
- `model_size`: Model size ('n', 's', 'm', 'l', 'x')
- `epochs`: Number of training epochs
- `batch`: Batch size (adjust based on GPU memory)
- `imgsz`: Input image size

### 5. Use Custom Model for Detection and Segmentation

After training, there are multiple ways to use the trained model:

#### Method 1: Detect, Segment and Output Cropped Images (Recommended)

Use `detect_and_crop.py` script to:
- Use trained YOLOv8 model for detection
- Use MobileSAM for precise segmentation of each detected object
- Output cropped images for each object (three versions: masked, bounding box, transparent background)

```bash
python detect_and_crop.py
```

Then input image path, the script will automatically:
1. Load trained model (default: `runs/detect/custom_yolo4/weights/best.pt`)
2. Detect objects in image
3. Segment each object
4. Save results to `cropped_objects` directory

**Output Files**:
- `annotated_result.jpg` - Annotated full image (with bounding boxes and masks)
- `01_classname_confidence_masked.jpg` - Masked version of each object (black background)
- `01_classname_confidence_box.jpg` - Bounding box crop of each object (with background)
- `01_classname_confidence_transparent.png` - Transparent background version of each object (object only)

#### Method 2: Use Example Script

```bash
python use_custom_model.py
```

#### Method 3: Use Directly in Code

```python
from yolo_mobilesam import YOLOv8_MobileSAM

# Use custom trained model
detector = YOLOv8_MobileSAM(
    yolo_model_path='runs/detect/custom_yolo4/weights/best.pt',  # Your model path
    sam_model_path='weights/mobile_sam.pt'
)

# Detect and segment
results = detector.detect_and_segment(
    image_path='test_image.jpg',
    conf_threshold=0.25,  # Adjust as needed
    save_path='result.jpg'
)

# View results
if results:
    print(f"Detected {len(results['masks'])} objects")
    for i, mask_info in enumerate(results['masks'], 1):
        print(f"  Object {i}: {mask_info['class']} (confidence: {mask_info['confidence']:.2f})")
```

### Training Tips

1. **Model Selection**: 
   - Start with `yolov8n.pt` (fast training)
   - Use `yolov8s.pt` or `yolov8m.pt` for higher accuracy

2. **Batch Size**: 
   - Sufficient GPU memory: batch=16-32
   - Limited GPU memory: batch=8-16
   - CPU only: batch=4-8

3. **Training Epochs**: 
   - Small dataset: 100-200 epochs
   - Large dataset: 50-100 epochs
   - Use early stopping (patience) to avoid overfitting

4. **Data Augmentation**: 
   - YOLOv8 enables data augmentation by default
   - Can adjust augmentation parameters in training script

5. **Validation**: 
   - Automatically validates on validation set during training
   - View results and curves in `runs/detect/experiment_name/` directory

### Training Output

After training, models are saved in:
- `runs/detect/experiment_name/weights/best.pt` - Best model (best performance on validation set)
- `runs/detect/experiment_name/weights/last.pt` - Last epoch model

Training logs and visualization results are also in the same directory.

## Using Trained Model for Detection and Segmentation

### Quick Start

After training, recommended to use `detect_and_crop.py` for detection and segmentation:

```bash
# 1. Ensure MobileSAM model is downloaded
python download_models.py

# 2. Run detection and segmentation script
python detect_and_crop.py

# 3. Input image path (without quotes)
# Example: D:\YS\test_photo\your_image.jpg
```

### Function Description

The `detect_and_crop.py` script will:

1. **Load Models**
   - Automatically use trained YOLOv8 model (default: `runs/detect/custom_yolo4/weights/best.pt`)
   - Load MobileSAM model for segmentation

2. **Detect and Segment**
   - Use YOLOv8 to detect objects in image
   - Use MobileSAM for precise segmentation of each detected object

3. **Output Results**
   - Save annotated full image (with bounding boxes and masks)
   - Generate 3 versions of cropped images for each object:
     - **Masked version** (`*_masked.jpg`): Full image, only showing object (black background)
     - **Bounding box version** (`*_box.jpg`): Cropped bounding box region (with background)
     - **Transparent background version** (`*_transparent.png`): Object only, transparent background

### Output Example

Assuming 3 objects detected: Mug, Spoon, Scissors

Output directory `cropped_objects/` will contain:
```
cropped_objects/
├── annotated_result.jpg                    # Annotated full image
├── 01_Mug_0.95_masked.jpg                 # Masked version of Mug
├── 01_Mug_0.95_box.jpg                    # Bounding box version of Mug
├── 01_Mug_0.95_transparent.png            # Transparent background version of Mug
├── 02_Spoon_0.92_masked.jpg               # Masked version of Spoon
├── 02_Spoon_0.92_box.jpg                  # Bounding box version of Spoon
├── 02_Spoon_0.92_transparent.png          # Transparent background version of Spoon
├── 03_Scissors_0.88_masked.jpg            # Masked version of Scissors
├── 03_Scissors_0.88_box.jpg               # Bounding box version of Scissors
└── 03_Scissors_0.88_transparent.png      # Transparent background version of Scissors
```

### Custom Usage

Can also use directly in code:

```python
from detect_and_crop import detect_segment_and_crop

# Use trained model
detect_segment_and_crop(
    custom_model_path='runs/detect/custom_yolo4/weights/best.pt',
    image_path='your_image.jpg',
    conf_threshold=0.25,  # Adjust detection confidence threshold
    output_dir='cropped_objects',
    save_annotated=True,   # Save annotated image
    save_individual=True,  # Save cropped images for each object
)
```

### For AnyGrasp (Robotic Grasping)

If used for robotic grasping tasks like AnyGrasp, recommended to use:

```python
from detect_for_anygrasp import detect_segment_and_save_masks_for_anygrasp

# Process both RGB and depth images
masks_info = detect_segment_and_save_masks_for_anygrasp(
    custom_model_path='runs/detect/custom_yolo4/weights/best.pt',
    rgb_image_path='rgb_image.jpg',
    depth_image_path='depth_image.png',  # Optional
    conf_threshold=0.25,
    output_dir='anygrasp_output',
    save_rgb_crops=True,
    save_depth_crops=True,
)

# Later can use saved masks to crop other depth images
from detect_for_anygrasp import apply_masks_to_depth_batch
apply_masks_to_depth_batch(
    masks_info_path='anygrasp_output/masks_info.json',
    depth_image_path='new_depth_image.png',
    output_dir='depth_crops_output'
)
```

## Complete Workflow

### From Dataset to Final Results

1. **Prepare Dataset** (Roboflow)
   ```bash
   python quick_process_roboflow.py your_dataset.zip
   ```

2. **Train Model**
   ```bash
   python train_yolo.py
   ```
   After training, model saved in `runs/detect/custom_yolo4/weights/best.pt`

3. **Use Model for Detection and Segmentation**
   ```bash
   python detect_and_crop.py
   ```
   Input image path, automatically detect, segment and output cropped images

4. **View Results**
   - Open `cropped_objects` directory
   - View cropped images for each object
   - View annotated full image

### Training Results Analysis

After training, you can view:
- `runs/detect/custom_yolo4/results.png` - Training curves
- `runs/detect/custom_yolo4/confusion_matrix.png` - Confusion matrix
- `runs/detect/custom_yolo4/val_batch0_*.jpg` - Validation set prediction results

Based on your training results (mAP50: 0.989, mAP50-95: 0.924), the model performs very well!

### Using Trained Model

After training, recommended to use `detect_and_crop.py` for detection and segmentation:

```bash
# 1. Ensure MobileSAM model is downloaded
python download_models.py

# 2. Run detection and segmentation script
python detect_and_crop.py

# 3. Input image path (or drag file)
# Example: D:\YS\test_photo\your_image.jpg
```

The script will automatically:
- Use trained YOLOv8 model to detect objects
- Use MobileSAM for precise segmentation of each object
- Output cropped images for each object to `cropped_objects` directory

**Output Example**:
- Detected 3 objects: Mug, Spoon, Scissors
- Each object generates 3 versions of cropped images
- Also saves annotated full image

## Complete Workflow Example

### From Dataset to Final Results

1. **Prepare Dataset** (Roboflow)
   ```bash
   python quick_process_roboflow.py your_dataset.zip
   ```

2. **Train Model**
   ```bash
   python train_yolo.py
   ```

3. **Use Model for Detection and Segmentation**
   ```bash
   python detect_and_crop.py
   ```

4. **View Results**
   - Open `cropped_objects` directory
   - View cropped images for each object
   - View annotated full image
