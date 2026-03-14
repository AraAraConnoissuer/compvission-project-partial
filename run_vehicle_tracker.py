from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from vehicle_tracking import VehicleTracker


def parse_int_list(raw_value: str) -> List[int]:
    tokens = [token.strip() for token in raw_value.split(",") if token.strip()]
    return [int(token) for token in tokens]


def parse_classes(raw_value: str) -> Optional[List[int]]:
    text = raw_value.strip().lower()
    if not text or text == "all":
        return None
    return parse_int_list(text)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simple overhead-friendly YOLO vehicle tracker"
    )
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Annotated output video path")
    parser.add_argument("--model", default="yolov8m.pt", help="YOLO model path")
    parser.add_argument(
        "--tracker",
        default="botsort.yaml",
        choices=["botsort.yaml", "bytetrack.yaml"],
        help="Tracking backend",
    )
    parser.add_argument("--conf", type=float, default=0.05, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference image size")
    parser.add_argument(
        "--classes",
        default="all",
        help="Class IDs to detect (comma-separated). Use 'all' to disable class filter.",
    )
    parser.add_argument(
        "--car-like-ids",
        default="2,3,5,7,67,73",
        help="IDs to treat as vehicles in top-down parking views",
    )
    parser.add_argument(
        "--topdown-mode",
        action="store_true",
        help=(
            "Legacy compatibility flag. When enabled, classes='all' defaults to "
            "car-like IDs for overhead parking views."
        ),
    )
    parser.add_argument("--json", default=None, help="Optional JSON output path")
    parser.add_argument("--csv", default=None, help="Optional CSV output path")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cpu or 0")
    parser.add_argument("--no-display", action="store_true", help="Disable live window")
    parser.add_argument(
        "--size-filter",
        action="store_true",
        help="Enable per-frame box-size outlier filtering.",
    )
    parser.add_argument(
        "--size-min-ratio",
        type=float,
        default=0.35,
        help="Keep boxes with area >= average_area * this value.",
    )
    parser.add_argument(
        "--size-max-ratio",
        type=float,
        default=2.5,
        help="Keep boxes with area <= average_area * this value.",
    )
    parser.add_argument(
        "--size-min-objects",
        type=int,
        default=4,
        help="Apply size filter only when at least this many objects exist in frame.",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=15,
        help="Print frame summary every N frames (0 disables)",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()

    car_like_ids = parse_int_list(args.car_like_ids)
    class_ids = parse_classes(args.classes)

    # Backward compatibility: if top-down mode is requested and no explicit class
    # filter is provided, use the broader car-like IDs that work better in overhead views.
    if args.topdown_mode and class_ids is None:
        class_ids = car_like_ids.copy()
    # Default behavior in this simplified runner remains top-down friendly.
    elif class_ids is None:
        class_ids = car_like_ids.copy()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    def on_frame_processed(frame_data):
        if args.print_every > 0 and frame_data["frame_index"] % args.print_every == 0:
            print(
                f"Frame {frame_data['frame_index']}: "
                f"{frame_data['object_count']} vehicle(s)"
            )

    tracker = VehicleTracker(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        vehicle_class_ids=class_ids,
        vehicle_class_names=None,
        tracker_type=args.tracker,
        device=args.device,
        imgsz=args.imgsz,
        car_like_class_ids=car_like_ids,
        on_frame_processed=on_frame_processed,
        max_history=60,
        max_inactive_frames=30,
        enable_size_filter=args.size_filter,
        size_filter_min_ratio=args.size_min_ratio,
        size_filter_max_ratio=args.size_max_ratio,
        size_filter_min_objects=args.size_min_objects,
    )

    try:
        frame_results = tracker.process_video(
            input_path=args.input,
            output_path=args.output,
            display=not args.no_display,
            export_json_path=args.json,
            export_csv_path=args.csv,
            annotate=True,
        )
    except (FileNotFoundError, RuntimeError, OSError, ValueError) as error:
        print(f"[ERROR] {error}")
        return 1

    print(f"Processed {len(frame_results)} frame(s)")
    print(f"Saved annotated video: {args.output}")
    if args.json:
        print(f"Saved JSON: {args.json}")
    if args.csv:
        print(f"Saved CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
