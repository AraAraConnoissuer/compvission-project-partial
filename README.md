# Modular Python Vehicle Tracking (YOLO + BoT-SORT/ByteTrack)

This project is a complete, runnable vehicle tracking system that supports two usage modes:

1. Standalone script mode (`run_vehicle_tracker.py`)
2. Importable module mode (`vehicle_tracking.VehicleTracker`)

It is designed for prerecorded video files and exposes structured per-frame tracking data for integration with other Python programs.

## Project Structure

```
computervision project/
  vehicle_tracking/
    __init__.py
    data_models.py          # Dataclasses for frame/object/track state
    engine.py               # Detection + tracking engine layer
    visualization.py        # Annotation/visualization layer
    exporters.py            # JSON/CSV export layer
    tracker.py              # Main API class (VehicleTracker)
  run_vehicle_tracker.py    # Standalone CLI runner
  example_import_usage.py   # Import/integration examples
  requirements.txt
```

## Installation

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

Notes:
- On first run, Ultralytics may download model weights (for example `yolov8m.pt`).
- Use a CUDA-enabled environment for faster processing if available.

## Run (Standalone Mode)

```bash
python run_vehicle_tracker.py \
  --input input_video.mp4 \
  --output outputs/annotated_video.mp4 \
  --model yolov8m.pt \
  --tracker botsort.yaml \
  --conf 0.35 \
  --iou 0.5 \
  --classes car,bus,truck,motorcycle \
  --json outputs/tracking_data.json \
  --csv outputs/tracking_data.csv
```

Useful options:
- `--no-display` disables live video window.
- Press `q` in the display window to stop early.
- `--print-every 30` prints a short frame summary every 30 frames.

## Importable Module Mode

```python
from vehicle_tracking import VehicleTracker


def on_frame_processed(frame_data):
    print(frame_data["frame_index"], frame_data["object_count"])


tracker = VehicleTracker(
    model_path="yolov8m.pt",
    conf_threshold=0.35,
    iou_threshold=0.5,
    vehicle_class_ids=[2, 5, 7, 3],  # car, bus, truck, motorcycle
    tracker_type="botsort.yaml",
    on_frame_processed=on_frame_processed,
)

results = tracker.process_video(
    input_path="input_video.mp4",
    output_path="outputs/annotated.mp4",
    display=True,
    export_json_path="outputs/tracking.json",
    export_csv_path="outputs/tracking.csv",
)

latest_tracks = tracker.get_latest_tracks()
print(latest_tracks)
```

## Frame-by-Frame Processing Example

```python
import cv2
from vehicle_tracking import VehicleTracker

tracker = VehicleTracker(model_path="yolov8m.pt", tracker_type="botsort.yaml")
cap = cv2.VideoCapture("input_video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
frame_index = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_data = tracker.process_frame(frame, frame_index, frame_index / fps)

    for obj in frame_data.objects:
        print(obj.track_id, obj.class_name, obj.confidence, obj.center)

    frame_index += 1

cap.release()
```

## Data Format

Each object contains:
- `track_id`
- `class_id`
- `class_name`
- `confidence`
- `bbox_xyxy`
- `center`
- `frame_index`
- `timestamp`
- `status`
- `trajectory`

Each frame result contains:
- `frame_index`
- `timestamp`
- `object_count`
- `objects`

`process_frame(...)` returns a `FrameTrackingResult` dataclass, and callback receives the same data in dictionary form.

## Key API Methods

- `process_frame(frame, frame_index, timestamp)`
- `process_video(input_path, output_path, display=True, ...)`
- `get_latest_tracks()`
- `get_track_history(track_id)`
- `get_track_state(track_id)`
- `get_all_track_states(include_inactive=True)`
- `export_data(json_path=..., csv_path=...)`

## What to Edit for Common Changes

- Input/output path:
  - Standalone: `--input` and `--output`
  - Import mode: `process_video(input_path=..., output_path=...)`

- Confidence threshold:
  - Standalone: `--conf 0.35`
  - Import mode: `VehicleTracker(conf_threshold=0.35)`

- Classes to track:
  - Standalone: `--classes car,bus,truck,motorcycle` (or IDs)
  - Import mode: `VehicleTracker(vehicle_class_ids=[2, 5, 7, 3])`

- Model size:
  - Use `--model yolov8n.pt` (faster) / `yolov8m.pt` (balanced) / `yolov8l.pt` (more accurate)

- Tracker type:
  - Use `--tracker botsort.yaml` (default, accuracy-focused)
  - Or `--tracker bytetrack.yaml` (lighter/faster)

## Notes on Tracking Stability

- IDs are stabilized by using YOLO tracking with `persist=True`.
- For better ID stability in prerecorded videos, default settings use:
  - `yolov8m.pt`
  - `botsort.yaml`
  - moderate confidence threshold (`0.35`)

## PyCharm Tips

- Mark project interpreter to your virtual environment.
- Run `run_vehicle_tracker.py` with CLI arguments from Run Configuration.
- For integration testing, run `example_import_usage.py` and edit `input_video.mp4` paths.
