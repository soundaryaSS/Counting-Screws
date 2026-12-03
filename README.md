# Counting-Screws

# Fastener Detection & Counting with YOLOv11 (MVTec Screws)

Automated detection, classification, and per-type counting of nuts, bolts, and screws using **YOLOv11-Small (`yolo11s`)** trained on the **MVTec Screws** dataset.

## Features
- Detects and classifies **13 fastener categories** (`type_001` – `type_013`).
- Converts MVTec rotated bounding boxes `[row_cy, col_cx, len1, len2, angle_rad]` into exact axis-aligned YOLO format `[cls, xc, yc, w, h]`.
- Counts detected fasteners per class using `collections.Counter` and visualizes annotated predictions.

---

## Dataset
- **Source**: MVTec Screws (`1920 × 1440` resolution images)
- **Classes**: 13 (`type_001` through `type_013`)
- **Splits** (384 total images, verified 0 train/test overlap):
  - **Train**: 269 images (3,119 annotations)
  - **Validation**: 55 images
  - **Test**: 60 images

### Note on Label Conversion
Standard `convert_coco` misaligns labels because MVTec stores 5-value oriented bounding boxes as `[row_cy, col_cx, len1, len2, angle_rad]` (with `y` first and `x` second, angle in radians).  
The notebook fixes this by converting each rotated box into its enclosing axis-aligned bounding box:
- `aw = |len1 * cos(phi)| + |len2 * sin(phi)|`
- `ah = |len1 * sin(phi)| + |len2 * cos(phi)|`
- Normalized `[xc, yc, w, h]` using `W = 1920`, `H = 1440`, followed by visual verification of ground-truth boxes before training.

---

## Model & Training Configuration
Trained in Google Colab (`Tesla T4`, `Ultralytics 8.4.219`, `Python 3.13.16`, `PyTorch 2.14.1+cu130`).

- **Base Model**: `yolo11s.pt` (181 layers, ~9.43M parameters, 21.7 GFLOPs, `nc=13`)
- **Optimizer**: `AdamW` (`lr=0.000588`, `momentum=0.9`, auto-selected)
- **Hyperparameters**:
  - `epochs`: 80 (`patience=20`)
  - `imgsz`: 800
  - `batch`: 8
  - Augmentations: `degrees=180.0`, `flipud=0.5`, `fliplr=0.5`, `close_mosaic=15`

---

## Results
Validation metrics on the 55-image validation split (`results.csv`):

| Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :---: | :---: | :---: | :---: |
| 77 (best mAP@50) | 0.987 | 0.986 | **0.998** | 0.841 |
| 80 (final) | 0.981 | **0.988** | 0.997 | **0.860** |

### Sample Inference (`screws_006.png`)
- **Settings**: `imgsz=800`, `conf=0.50`, `iou=0.45`
- **Detections**: 17 fasteners counted (`type_001`: 3, `type_002`: 2, `type_003`: 2, `type_004`: 2, `type_005`: 2, `type_006`: 2, `type_007`: 1, `type_008`: 2, `type_010`: 1)
- **Latency (Tesla T4)**: ~21.3 ms preprocess, ~41.8 ms inference, ~17.6 ms postprocess (~80.8 ms total/image)

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install ultralytics opencv-python matplotlib pandas numpy
```

### 2. Prepare Data & Paths
1. Place the MVTec Screws archive (`archive (1).zip`) in your Google Drive or local directory.
2. Update the Drive paths in `Counting.ipynb` (currently `/content/drive/MyDrive/nuts_bolts_screw-4/...`) and ensure `data.yaml` points to `train.txt`, `val.txt`, and `test.txt` with `nc: 13`.

### 3. Run Inference & Counting
```python
from collections import Counter
from ultralytics import YOLO

model = YOLO("path/to/yolo11s_accurate/weights/best.pt")
results = model.predict(source="path/to/image.png", imgsz=800, conf=0.50, iou=0.45)

detected_classes = [model.names[int(cls_id)] for cls_id in results[0].boxes.cls]
print("Detected Fasteners Count:", dict(Counter(detected_classes)))
```
