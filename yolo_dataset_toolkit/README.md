# YOLO Dataset Toolkit (Standalone)

This is a separate reusable program for dataset creation and custom YOLO training.

## Files
- `extract_frames.py` - Extract diverse frames from video for labeling.
- `prepare_dataset.py` - Build YOLO `train/val` folders and generate `dataset.yaml`.
- `train_yolo.py` - Train custom YOLO model.
- `annotation_settings.md` - Recommended labeling rules for overhead parking footage.

## Setup
```bash
cd "C:\Users\Lanz Ordona\Documents\computervision project\yolo_dataset_toolkit"
pip install -r requirements.txt
```

## 1) Extract Frames
```bash
python extract_frames.py --video "C:\Users\Lanz Ordona\Documents\computervision project\input_video.mp4" --output "raw/images" --stride 8 --min-diff 3.5 --max-frames 800
```

## 2) Annotate
- Annotate images in `raw/images`.
- Save YOLO label txt files in `raw/labels` with matching filenames.

## 3) Prepare Dataset
```bash
python prepare_dataset.py --images "raw/images" --labels "raw/labels" --output "dataset" --val-ratio 0.2 --class-name vehicle
```

## 4) Train
```bash
python train_yolo.py --data "dataset/dataset.yaml" --model yolov8m.pt --imgsz 1280 --epochs 100 --batch 8 --device 0 --name parking_vehicle_custom
```

## 5) Use the Trained Model in Your Tracker
Use the output model path:
`runs/detect/parking_vehicle_custom/weights/best.pt`

In your tracker program, pass it using `--model`.
