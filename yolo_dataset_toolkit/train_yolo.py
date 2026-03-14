from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO model on your custom dataset")
    parser.add_argument("--data", required=True, help="Path to dataset.yaml")
    parser.add_argument(
        "--model",
        default="yolov8m.pt",
        help="Base model path/name (e.g. yolov8n.pt, yolov8m.pt)",
    )
    parser.add_argument("--imgsz", type=int, default=1280, help="Training image size")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", default="0", help="GPU id (e.g. 0) or cpu")
    parser.add_argument("--project", default="runs/detect", help="Training output project folder")
    parser.add_argument("--name", default="parking_vehicle_custom", help="Training run name")
    parser.add_argument("--patience", type=int, default=30, help="Early-stopping patience")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] dataset.yaml not found: {data_path}")
        return 1

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        pretrained=True,
    )

    best_path = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"Training finished. Best model should be at: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
